"""Bandingkan varian pengklasifikasi pada data uji sintetis dan struk asli.

Untuk setiap entri `training.MODEL_VARIANTS` skrip ini melatih model evaluasi
dengan protokol yang sama seperti `train_real_model.py` (train saja + augmentasi
noise + data struk asli untuk latihan + katalog tanpa produk held-out), lalu
mencetak dan menulis satu baris metrik:

    variant, synthetic_acc_15, synthetic_acc_9, synthetic_macro_f1_15,
    real_acc_15, real_acc_9, real_macro_f1_9,
    d_acc_15, d_acc_9, d_macro_f1_9, d_synthetic_acc_15

Empat kolom `d_*` adalah selisih varian terhadap `baseline_metrics.json` (Naive
Bayes lama) untuk metrik yang sama: `real_acc_15`, `real_acc_9`,
`real_macro_f1_9`, dan `synthetic_acc_15`. Selisih yang sama juga dicetak ke
stdout; kolomnya ada di CSV supaya checklist rencana bisa diaudit dari berkas,
bukan dari log terminal yang hilang.

Usage (dari direktori `ML/`):

    .venv/bin/python compare_models.py \
        --base Dataset_SmartReceipt_Sintetis.csv \
        --catalog Dataset_Katalog_Indonesia_Sintetis_v1.csv \
        --real-train real_struk_train.csv \
        --real-test real_struk_indonesia.csv

    # pilih C lewat cross-validation pada real_struk_train.csv, lalu bandingkan
    .venv/bin/python compare_models.py ... --c-grid

    # ukur dampak lapisan katalog (katalog -> model) pada set uji
    .venv/bin/python compare_models.py ... --use-catalog

`--use-catalog` hanya **mengukur**, bukan memilih apa pun: untuk tiap baris uji
struk asli, `CatalogMatcher.match` dicoba lebih dulu; bila cocok, kategori
katalog dipakai, bila tidak, prediksi model. Kolom `real_acc_9_catalog`,
`real_macro_f1_9_catalog`, dan `catalog_coverage` ditambahkan di samping angka
tanpa katalog, sehingga keduanya bisa dibandingkan langsung pada model dan
baris uji yang sama.

Aturan pemilihan `C` (`--c-grid`, default `--select-on-cv`)
----------------------------------------------------------
`real_struk_indonesia.csv` adalah **set uji**. Memilih `C` berdasarkan
akurasinya akan membuat angka itu tidak lagi held-out. Karena itu `C` dipilih
dengan cross-validation atas `real_struk_train.csv` saja, memakai resep yang
persis sama dengan produksi (fitur union, data sintetis ber-noise, dan baris
struk asli lipatan latih dengan augmentasi noise yang sama). Set uji baru
disentuh setelah `C` terpilih, sekali, untuk tabel perbandingan akhir.

Filter sekunder tetap berlaku: `C` hanya layak bila `synthetic_acc_15` pada
split uji sintetis tidak turun lebih dari 0,01 di bawah baseline Naive Bayes
yang digantikan (0,721 -> lantai 0,711). Di antara `C` yang lolos, dipilih
rata-rata akurasi CV tertinggi.

`--select-on-test` mempertahankan perilaku lama (memilih `C` langsung dari
`real_acc_9` pada set uji). **Jangan dipakai untuk angka laporan** — flag ini
hanya untuk mereproduksi hasil Task 3 versi awal.
"""

from __future__ import annotations

import argparse
import json
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

import training as T
from catalog_lookup import DEFAULT_ASSET_PATH as CATALOG_ASSET_PATH
from catalog_lookup import CatalogMatcher
from preprocessing import TextPreprocessor
from train_real_model import load_csv

HERE = Path(__file__).resolve().parent
CSV_PATH = HERE / "hasil_perbandingan_model.csv"
GRID_CSV_PATH = HERE / "hasil_grid_C.csv"
BASELINE_PATH = HERE / "baseline_metrics.json"

#: Nilai `C` yang diuji pada `--c-grid` (Task 3 Step 7).
C_GRID: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0)

#: Batas penurunan `synthetic_acc_15` terhadap baseline saat memilih `C`.
SYNTHETIC_DROP_TOLERANCE = 0.01

#: Benih lipatan CV. Dipatok agar pemilihan `C` dapat direproduksi.
CV_SEED = 42

METRIC_KEYS = (
    "synthetic_acc_15",
    "synthetic_acc_9",
    "synthetic_macro_f1_15",
    "real_acc_15",
    "real_acc_9",
    "real_macro_f1_9",
    # Hanya terisi saat --use-catalog: urutan katalog -> model.
    "real_acc_9_catalog",
    "real_macro_f1_9_catalog",
    "catalog_coverage",
)

GRID_COLUMNS = (
    "C",
    "cv_real_acc_mean",
    "cv_real_acc_std",
    "synthetic_acc_15",
    "synthetic_acc_9",
)

#: Kolom selisih terhadap baseline dan metrik sumbernya. Urutannya menentukan
#: urutan kolom di CSV (ditambahkan setelah metrik yang sudah ada).
DELTA_COLUMNS: tuple[tuple[str, str], ...] = (
    ("d_acc_15", "real_acc_15"),
    ("d_acc_9", "real_acc_9"),
    ("d_macro_f1_9", "real_macro_f1_9"),
    ("d_synthetic_acc_15", "synthetic_acc_15"),
)


def evaluate(
    model,
    synthetic_test: pd.DataFrame,
    real_test: pd.DataFrame | None,
    matcher: CatalogMatcher | None = None,
) -> dict:
    """Hitung metrik pada test sintetis dan (bila ada) test struk asli.

    Bila ``matcher`` diberikan, ``real_*`` juga dihitung untuk urutan
    **katalog -> model**: setiap baris uji dicocokkan ke katalog lebih dulu
    (teks mentah ``receipt_text``, dinormalkan sekali di dalam matcher); baris
    yang cocok memakai kategori katalog, sisanya jatuh ke prediksi model.
    """
    synthetic_pred = model.predict(synthetic_test["text"])
    synthetic_truth = synthetic_test["kategori"]
    row = {
        "synthetic_acc_15": float(accuracy_score(synthetic_truth, synthetic_pred)),
        "synthetic_acc_9": float(
            accuracy_score(
                T.to_app_categories(synthetic_truth),
                T.to_app_categories(synthetic_pred),
            )
        ),
        "synthetic_macro_f1_15": float(
            f1_score(synthetic_truth, synthetic_pred, average="macro")
        ),
    }
    if real_test is not None:
        real_pred = model.predict(real_test["text"])
        real_truth = real_test["kategori"]
        row.update(
            {
                "real_acc_15": float(accuracy_score(real_truth, real_pred)),
                "real_acc_9": float(
                    accuracy_score(
                        T.to_app_categories(real_truth),
                        T.to_app_categories(real_pred),
                    )
                ),
                "real_macro_f1_9": float(
                    f1_score(
                        T.to_app_categories(real_truth),
                        T.to_app_categories(real_pred),
                        average="macro",
                    )
                ),
            }
        )
        if matcher is not None:
            combined, hits = catalog_first_predictions(
                matcher, real_test["receipt_text"], real_pred
            )
            row.update(
                {
                    "real_acc_9_catalog": float(
                        accuracy_score(
                            T.to_app_categories(real_truth),
                            T.to_app_categories(combined),
                        )
                    ),
                    "real_macro_f1_9_catalog": float(
                        f1_score(
                            T.to_app_categories(real_truth),
                            T.to_app_categories(combined),
                            average="macro",
                        )
                    ),
                    "catalog_coverage": hits / len(real_test),
                }
            )
    return row


def catalog_first_predictions(
    matcher: CatalogMatcher, raw_texts, model_predictions
) -> tuple[list[str], int]:
    """Ganti prediksi model dengan kategori katalog bila katalog cocok.

    Mengembalikan prediksi gabungan dan jumlah baris yang cocok (hit katalog).
    Teks yang diberikan adalah ``receipt_text`` **mentah**; matcher menormalkan
    sendiri, jadi jangan kirim kolom ``text`` yang sudah dinormalkan.
    """
    combined: list[str] = []
    hits = 0
    for raw, prediction in zip(raw_texts, model_predictions):
        hit = matcher.match(raw)
        if hit is None:
            combined.append(prediction)
        else:
            hits += 1
            combined.append(hit[0])
    return combined, hits


def fit_on_frame(
    factory,
    base: pd.DataFrame,
    real_train: pd.DataFrame | None,
    preprocessor: TextPreprocessor,
    real_noise_copies: int,
    seed: int = 1,
):
    """Latih `factory()` pada frame latih produksi + baris struk asli tertentu.

    `base` adalah keluaran `training.base_training_frame` (sintetis ber-noise +
    katalog). Komposisi akhirnya memakai `training.training_frame`, jadi resep
    lipatan CV tidak bisa menyimpang dari resep produksi.
    """
    frame = T.training_frame(base, real_train, preprocessor, real_noise_copies, seed)
    return factory().fit(frame["text"], frame["kategori"])


def make_cv_splits(
    labels: pd.Series, seed: int = CV_SEED
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
    """Lipatan CV atas baris struk asli, beserta deskripsinya.

    Tangga yang dipakai:

    1. 3 lipatan StratifiedKFold bila setiap kelas punya >= 3 anggota;
    2. 2 lipatan bila ada kelas dengan 2 anggota;
    3. bila ada kelas dengan 1 anggota, kelas itu tidak bisa dilipat sama
       sekali (scikit-learn menolak stratifikasi kelas beranggota 1). Kelas
       tersebut dikeluarkan dari **penilaian** — tetapi barisnya tetap ikut
       setiap lipatan latih — lalu tangga diulang pada sisa kelas;
    4. bila tetap mustahil, satu holdout 25% non-stratified.

    Mengembalikan indeks posisional terhadap `labels` (0..n-1), sehingga
    pemanggil bisa mengambil baris dari frame aslinya.
    """
    labels = labels.reset_index(drop=True)
    positions = np.arange(len(labels))
    counts = labels.value_counts()

    dropped: list[str] = []
    eval_mask = np.ones(len(labels), dtype=bool)
    if int(counts.min()) < 2:
        keep = set(counts[counts >= 2].index)
        dropped = sorted(set(counts.index) - keep)
        eval_mask = labels.isin(keep).to_numpy()
    eval_positions = positions[eval_mask]
    eval_labels = labels.to_numpy()[eval_mask]
    eval_counts = pd.Series(eval_labels).value_counts()

    if len(eval_counts) and int(eval_counts.min()) >= 3:
        splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        pairs = list(splitter.split(eval_positions, eval_labels))
        description = "3-fold StratifiedKFold"
    elif len(eval_counts) and int(eval_counts.min()) >= 2:
        splitter = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)
        pairs = list(splitter.split(eval_positions, eval_labels))
        description = "2-fold StratifiedKFold"
    else:
        _, holdout = train_test_split(
            eval_positions, test_size=0.25, random_state=seed
        )
        pairs = [holdout]
        description = "holdout 25% non-stratified"

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for _, held in pairs:
        test_positions = eval_positions[held]
        in_test = np.zeros(len(labels), dtype=bool)
        in_test[test_positions] = True
        splits.append((positions[~in_test], test_positions))

    if dropped:
        description += (
            f"; kelas {dropped} ({int(counts[dropped].sum())} baris) tidak dinilai "
            "karena anggotanya < 2, tetapi tetap ikut latih di setiap lipatan"
        )
    return splits, description


def cv_real_accuracy(
    factory,
    base: pd.DataFrame,
    real_train: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    preprocessor: TextPreprocessor,
    real_noise_copies: int,
    seed: int = 1,
) -> tuple[float, float, list[float]]:
    """Akurasi 9 kategori pada baris struk asli yang ditahan tiap lipatan."""
    scores: list[float] = []
    for train_positions, test_positions in splits:
        fold_real = real_train.iloc[train_positions].reset_index(drop=True)
        model = fit_on_frame(
            factory, base, fold_real, preprocessor, real_noise_copies, seed
        )
        held = T.prepare(real_train.iloc[test_positions], preprocessor)
        predicted = model.predict(held["text"])
        scores.append(
            float(
                accuracy_score(
                    T.to_app_categories(held["kategori"]),
                    T.to_app_categories(predicted),
                )
            )
        )
    return float(np.mean(scores)), float(np.std(scores)), scores


def print_table(rows: list[dict], columns: tuple[str, ...] | None = None) -> None:
    frame = pd.DataFrame(rows)
    if columns is None:
        columns = tuple(
            ["variant", *[key for key in METRIC_KEYS if key in frame.columns]]
        )
    print()
    print(frame[list(columns)].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def print_baseline_deltas(rows: list[dict]) -> None:
    if not BASELINE_PATH.exists():
        print(f"\n[baseline] {BASELINE_PATH.name} tidak ada; selisih dilewati")
        return
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    print("\nSelisih terhadap baseline Naive Bayes lama:")
    for row in rows:
        deltas = [
            f"{key} {row[key] - baseline[key]:+.3f}"
            for key in METRIC_KEYS
            if key in row and key in baseline
        ]
        print(f"  {row['variant']:<18} " + ", ".join(deltas))


def add_baseline_deltas(rows: list[dict]) -> list[dict]:
    """Tambahkan kolom ``d_*`` ke setiap baris (varian minus baseline).

    Metrik sumber diambil dari ``baseline_metrics.json``; bila berkas itu tidak
    ada, tidak ada kolom yang ditambahkan dan tabel tetap ditulis apa adanya.
    Nilai dibiarkan penuh (tanpa pembulatan) supaya CSV bisa dihitung ulang.
    """
    if not BASELINE_PATH.exists():
        print(f"\n[baseline] {BASELINE_PATH.name} tidak ada; kolom d_* dilewati")
        return rows
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    for row in rows:
        for delta_key, metric_key in DELTA_COLUMNS:
            if metric_key in row and metric_key in baseline:
                row[delta_key] = row[metric_key] - baseline[metric_key]
    return rows

def synthetic_floor() -> float:
    """Lantai `synthetic_acc_15`: baseline dikurangi toleransi penurunan."""
    anchor = None
    if BASELINE_PATH.exists():
        baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
        anchor = baseline.get("synthetic_acc_15")
    if anchor is None:
        raise SystemExit(
            f"{BASELINE_PATH.name} tidak memuat synthetic_acc_15; "
            "lantai filter sintetis tidak bisa ditentukan"
        )
    return float(anchor) - SYNTHETIC_DROP_TOLERANCE


def select_c(grid_rows: list[dict]) -> dict:
    """Pilih C: lolos lantai sintetis, lalu akurasi CV struk asli tertinggi."""
    floor = synthetic_floor()
    eligible = [row for row in grid_rows if row["synthetic_acc_15"] >= floor]
    if not eligible:
        raise SystemExit(
            f"tidak ada C yang menjaga synthetic_acc_15 >= {floor:.3f}; "
            "periksa ulang grid sebelum memilih"
        )
    chosen = max(
        eligible,
        key=lambda row: (row["cv_real_acc_mean"], row["synthetic_acc_15"], row["C"]),
    )
    print(
        f"\n[grid] lantai synthetic_acc_15 = {floor:.3f} "
        f"(baseline - {SYNTHETIC_DROP_TOLERANCE:g})"
    )
    print(
        "[grid] lolos lantai: "
        + ", ".join(f"C={row['C']:g}" for row in eligible)
    )
    print(
        f"[grid] C terpilih = {chosen['C']:g} "
        f"(cv_real_acc_mean={chosen['cv_real_acc_mean']:.3f} "
        f"+/- {chosen['cv_real_acc_std']:.3f}, "
        f"synthetic_acc_15={chosen['synthetic_acc_15']:.3f})"
    )
    return chosen


def select_c_on_test(grid_rows: list[dict]) -> dict:
    """Perilaku lama: pilih C dari `real_acc_9` set uji. BUKAN untuk laporan."""
    floor = synthetic_floor()
    eligible = [
        row
        for row in grid_rows
        if row["synthetic_acc_15"] >= floor and "real_acc_9" in row
    ]
    if not eligible:
        raise SystemExit("tidak ada C yang bisa dipilih pada set uji")
    chosen = max(eligible, key=lambda row: (row["real_acc_9"], row["C"]))
    print(
        "\n[grid] PERINGATAN: C dipilih dari real_acc_9 pada set uji "
        "(--select-on-test). Angka ini tidak sah untuk laporan."
    )
    print(
        f"[grid] C terpilih = {chosen['C']:g} (real_acc_9={chosen['real_acc_9']:.3f})"
    )
    return chosen


def report_gate(rows: list[dict]) -> bool:
    """Cetak status gerbang Step 6: lr_union - nb_char pada real_acc_9 >= 0.03."""
    by_variant = {row["variant"]: row for row in rows}
    if "nb_char" not in by_variant or "lr_union" not in by_variant:
        return False
    if "real_acc_9" not in by_variant["lr_union"]:
        print("\n[gate] --real-test tidak diberikan; gerbang real_acc_9 tidak bisa diuji")
        return False
    delta = by_variant["lr_union"]["real_acc_9"] - by_variant["nb_char"]["real_acc_9"]
    passed = delta >= 0.03 - 1e-12
    print(
        f"\n[gate] real_acc_9 lr_union - nb_char = {delta:+.3f} "
        f"(butuh >= +0.030) -> {'LULUS' if passed else 'GAGAL'}"
    )
    return passed


def print_catalog_summary(rows: list[dict]) -> None:
    """Cetak dampak katalog: real_acc_9 dan macro-F1-9 dengan vs tanpa katalog."""
    if not rows or "real_acc_9_catalog" not in rows[0]:
        return
    print("\n[dampak katalog] urutan katalog -> model pada set uji struk asli:")
    for row in rows:
        print(
            f"  {row['variant']:<18} "
            f"real_acc_9 {row['real_acc_9']:.3f} -> {row['real_acc_9_catalog']:.3f} "
            f"({row['real_acc_9_catalog'] - row['real_acc_9']:+.3f}), "
            f"macro_f1_9 {row['real_macro_f1_9']:.3f} -> "
            f"{row['real_macro_f1_9_catalog']:.3f}, "
            f"coverage {row['catalog_coverage']:.3f}"
        )


def run_comparison(
    variants: list[tuple[str, object]],
    train: pd.DataFrame,
    catalog: pd.DataFrame | None,
    preprocessor: TextPreprocessor,
    held_out: set[str],
    synthetic_test: pd.DataFrame,
    real_test: pd.DataFrame | None,
    real_train: pd.DataFrame | None,
    args,
    matcher: CatalogMatcher | None = None,
) -> list[dict]:
    """Latih setiap varian dengan resep produksi lalu ukur metriknya."""
    rows: list[dict] = []
    for label, factory in variants:
        started = time.perf_counter()
        model = T.fit_eval_model(
            train,
            catalog,
            preprocessor,
            held_out_products=held_out,
            n_noisy=args.noise_copies,
            seed=1,
            real_train=real_train,
            real_noise_copies=args.real_noise_copies,
            model_factory=factory,
        )
        row = {
            "variant": label,
            **evaluate(model, synthetic_test, real_test, matcher),
        }
        rows.append(row)
        print(
            f"  selesai {label} dalam {time.perf_counter() - started:.1f} detik",
            flush=True,
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, action="append", default=[])
    parser.add_argument("--real-train", type=Path, action="append", default=[])
    parser.add_argument("--real-test", type=Path)
    parser.add_argument(
        "--rules",
        type=Path,
        default=None,
        help="Override tabel aturan preprocessing (default: assets/text_normalization_id.json)",
    )
    parser.add_argument(
        "--use-catalog",
        action="store_true",
        help=(
            "Ukur dampak lapisan katalog: tiap baris real-test dicocokkan ke "
            "smart_receipt/assets/katalog_produk.json lebih dulu; baris yang "
            "cocok memakai kategori katalog, sisanya prediksi model. Menambah "
            "kolom real_acc_9_catalog, real_macro_f1_9_catalog, catalog_coverage."
        ),
    )
    parser.add_argument("--noise-copies", type=int, default=T.DEFAULT_NOISE_COPIES)
    parser.add_argument(
        "--real-noise-copies",
        type=int,
        default=T.DEFAULT_REAL_NOISE_COPIES,
    )
    parser.add_argument(
        "--c-grid",
        action="store_true",
        help=(
            "Alih-alih tabel tiga varian, latih lr_union untuk C di "
            f"{list(C_GRID)}, pilih C, lalu tulis tabel perbandingan akhir."
        ),
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--select-on-cv",
        dest="select_on_cv",
        action="store_true",
        default=True,
        help=(
            "Pilih C dengan cross-validation pada --real-train (default). "
            "Set uji tidak dibaca sampai C terpilih."
        ),
    )
    selection.add_argument(
        "--select-on-test",
        dest="select_on_cv",
        action="store_false",
        help=(
            "Pilih C dari real_acc_9 pada --real-test. Hanya untuk mereproduksi "
            "perilaku lama; JANGAN dipakai untuk angka laporan."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Path CSV tabel perbandingan (default: hasil_perbandingan_model.csv)"
        ),
    )
    parser.add_argument(
        "--grid-output",
        type=Path,
        default=None,
        help="Path CSV tabel grid CV (default: hasil_grid_C.csv)",
    )
    args = parser.parse_args()
    output = args.output or CSV_PATH
    grid_output = args.grid_output or GRID_CSV_PATH
    if not args.c_grid and not args.select_on_cv:
        parser.error("--select-on-test hanya berlaku bersama --c-grid")

    preprocessor = TextPreprocessor(args.rules)
    matcher = None
    if args.use_catalog:
        if not CATALOG_ASSET_PATH.exists():
            parser.error(
                f"{CATALOG_ASSET_PATH} tidak ada; bangun asetnya dulu dengan "
                "catalog_lookup.build_catalog_asset"
            )
        matcher = CatalogMatcher(CATALOG_ASSET_PATH, preprocessor)
        print(
            f"[katalog] {len(matcher.entries)} entri dari {CATALOG_ASSET_PATH.name}"
        )
    base = load_csv(args.base, preprocessor)
    train, validation, test = T.split_dataset(base, preprocessor)

    catalogs = [load_csv(path, preprocessor) for path in args.catalog]
    catalog = pd.concat(catalogs, ignore_index=True) if catalogs else None

    real_train_frames = [load_csv(path, preprocessor) for path in args.real_train]
    real_train = (
        pd.concat(real_train_frames, ignore_index=True)
        if real_train_frames
        else None
    )

    def load_real_test() -> pd.DataFrame | None:
        """Muat set uji struk asli, dengan penjaga kebocoran train/test.

        Dipanggil malas: saat `--c-grid --select-on-cv`, file uji tidak dibaca
        sama sekali sampai `C` terpilih.
        """
        if args.real_test is None:
            return None
        frame = T.prepare(load_csv(args.real_test, preprocessor), preprocessor)
        if real_train is not None:
            shared = set(real_train["receipt_text"]) & set(frame["receipt_text"])
            assert not shared, (
                f"{len(shared)} teks muncul di --real-train dan --real-test, "
                f"mis. {sorted(shared)[:3]}"
            )
        return frame

    # Mode yang memilih C dari set uji memang butuh set uji sejak awal; mode CV
    # sengaja menundanya sampai pemilihan selesai.
    real_test = (
        load_real_test()
        if not (args.c_grid and args.select_on_cv)
        else None
    )

    held_out: set[str] = set()
    for frame in (validation, test):
        if "nama_produk" in frame.columns:
            held_out |= set(frame["nama_produk"])

    print(
        f"train={len(train)}, val={len(validation)}, test sintetis={len(test)}, "
        f"real-train={0 if real_train is None else len(real_train)}, "
        f"real-test="
        + (f"{len(real_test)}" if real_test is not None else
           ("ditunda" if args.real_test is not None else "0"))
    )

    started = time.perf_counter()

    if not args.c_grid:
        variants = [(name, factory) for name, factory in T.MODEL_VARIANTS.items()]
        rows = run_comparison(
            variants,
            train,
            catalog,
            preprocessor,
            held_out,
            test,
            real_test,
            real_train,
            args,
            matcher=matcher,
        )
        print_table(rows)
        print_catalog_summary(rows)
        print_baseline_deltas(rows)
        report_gate(rows)
        add_baseline_deltas(rows)
        pd.DataFrame(rows).to_csv(output, index=False)
        print(f"\nTabel ditulis ke {output}")
    else:
        if real_train is None:
            raise SystemExit("--c-grid memerlukan --real-train untuk CV")
        if args.select_on_cv and args.real_test is not None:
            print(
                "[cv] set uji struk asli TIDAK dibaca selama pemilihan C; "
                "baru dipakai setelah C terpilih"
            )

        # Augmentasi sintetis + katalog dihitung sekali dan dipakai semua lipatan.
        base_frame = T.base_training_frame(
            train,
            catalog,
            preprocessor,
            held_out_products=held_out,
            n_noisy=args.noise_copies,
            seed=1,
        )
        splits, split_description = (
            make_cv_splits(real_train["kategori"]) if args.select_on_cv else (None, None)
        )
        if splits is not None:
            print(
                f"[cv] {split_description}; {len(splits)} lipatan atas "
                f"real_struk_train (n={len(real_train)})"
            )
        else:
            print("[cv] dilewati: --select-on-test memilih C dari set uji")

        grid_rows: list[dict] = []
        for C in C_GRID:
            factory = partial(T.build_model, C=C)
            cv_started = time.perf_counter()
            if splits is not None:
                cv_mean, cv_std, scores = cv_real_accuracy(
                    factory,
                    base_frame,
                    real_train,
                    splits,
                    preprocessor,
                    args.real_noise_copies,
                )
            else:
                cv_mean, cv_std, scores = float("nan"), float("nan"), []
            model = fit_on_frame(
                factory,
                base_frame,
                real_train,
                preprocessor,
                args.real_noise_copies,
            )
            row = {
                "C": C,
                "cv_real_acc_mean": cv_mean,
                "cv_real_acc_std": cv_std,
                **evaluate(model, test, real_test, matcher),
            }
            grid_rows.append(row)
            print(
                f"  C={C:g}: cv_real_acc={cv_mean:.3f}+/-{cv_std:.3f} "
                f"lipatan={[round(score, 3) for score in scores]} "
                f"synthetic_acc_15={row['synthetic_acc_15']:.3f} "
                f"({time.perf_counter() - cv_started:.1f} detik)",
                flush=True,
            )

        print_table(grid_rows, GRID_COLUMNS)
        pd.DataFrame(grid_rows)[list(GRID_COLUMNS)].to_csv(
            grid_output, index=False
        )
        print(f"[grid] tabel CV ditulis ke {grid_output}")

        chosen = (
            select_c(grid_rows)
            if args.select_on_cv
            else select_c_on_test(grid_rows)
        )
        chosen_c = chosen["C"]

        # Baru sekarang set uji struk asli disentuh, sekali, dengan C terpilih.
        if args.real_test is not None:
            if real_test is None:
                real_test = load_real_test()
            print(
                f"\n[final] tabel perbandingan pada set uji, C={chosen_c:g} "
                "(set uji pertama kali dipakai di sini)"
            )
            variants = [
                ("nb_char", T.build_nb_model),
                ("lr_char", partial(T.build_lr_char_model, C=chosen_c)),
                ("lr_union", partial(T.build_model, C=chosen_c)),
            ]
            rows = run_comparison(
                variants,
                train,
                catalog,
                preprocessor,
                held_out,
                test,
                real_test,
                real_train,
                args,
                matcher=matcher,
            )
            print_table(rows)
            print_catalog_summary(rows)
            print_baseline_deltas(rows)
            report_gate(rows)
            add_baseline_deltas(rows)
            pd.DataFrame(rows).to_csv(output, index=False)
            print(f"\nTabel ditulis ke {output}")
            if abs(chosen_c - T.DEFAULT_PARAMS["C"]) > 1e-12:
                print(
                    f"[catatan] C terpilih {chosen_c:g} != DEFAULT_PARAMS "
                    f"{T.DEFAULT_PARAMS['C']:g}; pin nilai itu di training.py lalu "
                    "jalankan ulang skrip tanpa --c-grid."
                )
        else:
            print("\n[final] --real-test tidak diberikan; tabel perbandingan dilewati")

    print(f"Total waktu: {time.perf_counter() - started:.1f} detik")


if __name__ == "__main__":
    main()
