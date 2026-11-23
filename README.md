# PCVK_Proyek — SmartReceipt Analyzer

Proyek mata kuliah **Pengolahan Citra** (PCVK): pengenalan teks struk
belanja (OCR) yang dibangun **dari nol**, tanpa library OCR siap pakai
dan tanpa deep learning.

Proyek ini merupakan turunan dari **PBL SmartReceipt Analyzer** — aplikasi
Flutter pencatat pengeluaran yang membaca struk belanja dan
mengklasifikasikan item ke kategori secara otomatis.

---

## Status (per 23 Nov 2026)

Pipeline OCR klasik **pure-ML** (basis arsitektur Aldi yang ditingkatkan
dengan pelatihan hibrida karakter asli `ML/Dataset Citra` + sintetis serta
praproses foto nyata) sudah lengkap, terintegrasi penuh, dan berjalan di
aplikasi Flutter:

- **Rujukan Python** (`ML/ocr/`) — panen karakter asli (`harvest_real.py`),
  render sintetis (`render_dataset.py`), pelatihan `LinearSVC` 1.844-dim +
  `CharLM` 5-gram + `Lexicon` + `Templates`, dan benchmark multi-suite
  (`benchmark_real.py`).
- **Port Dart** (`smart_receipt/lib/ocr/classical/`, 16 file) — pipeline
  yang sama, diimplementasikan ulang dalam Dart murni dan dijalankan di
  isolate terpisah di perangkat.
- Keduanya dijaga identik oleh **uji paritas** (`flutter test`: 200 golden
  vectors sintetis+asli + `receipts_v2` + foto nyata).

| Komponen | Status |
|---|---|
| `ML/ocr/` — pipeline Python pure-ML (hibrida karakter asli + sintetis) | ✅ Aktif (`220/220` pytest) |
| `smart_receipt/lib/ocr/classical/` — port Dart (produksi) | ✅ Aktif (`178/178` flutter test) |
| Aset model (`assets/ocr/`: `char_clf`, `lm`, `lexicon`, `templates` — 1,60 MB) | ✅ Termasuk build |
| `ML/Dataset Citra/` + COCO ZIP + `transcripts_real.json` (622 struk asli) | ✅ Tersimpan lengkap |
| `ML/uts/`, `Document/`, notebook & model klasifikasi kategori | ✅ Tersimpan lengkap |
| Parser struk (`receipt_parser.dart`) | ✅ Aktif (termasuk perbaikan `Disc.` & alamat) |
| Build iOS CI (`.github/workflows/build_ios.yml`, `macos-15-intel`) | ✅ Siap rilis |
| `ML/ocr_classical_legacy/` — arsip laporan & grafik pipeline lama | 📦 Arsip |

> Dokumentasi lengkap ada di folder [`docs/`](docs/README.md). Mulai dari
> [Ringkasan Proyek](docs/01-ringkasan-proyek.md).

---

## Struktur Repositori

```
PCVK_Proyek/
├── ML/                         ← pipeline OCR pure-ML + dataset & laporan
│   ├── ocr/                    ← pipeline aktif (praproses, panen asli, fitur, latih, decode, benchmark)
│   ├── tests/                  ← pytest (220 unit test)
│   ├── Dataset Citra/          ← 622 foto struk asli + transcripts_real.json
│   ├── uts/                    ← laporan & notebook UTS PBL ML
│   ├── ocr_classical_legacy/   ← arsip hasil & grafik pipeline lama
│   └── README.md               ← detail metodologi & hasil evaluasi
├── smart_receipt/              ← aplikasi Flutter
│   ├── lib/
│   │   ├── ocr/                ← antarmuka OCR + parser + klasifikasi
│   │   │   └── classical/      ← port Dart pipeline (produksi)
│   │   ├── screens/            ← 13 berkas layar aplikasi
│   │   ├── services/           ← analitik, prediksi, evaluasi model
│   │   ├── providers/          ← state management (provider)
│   │   ├── models/             ← model data & taksonomi kategori
│   │   └── helpers/            ← SQLite (sqflite)
│   ├── assets/                 ← model JSON (OCR 1,60 MB & klasifikasi)
│   └── test/                   ← pengujian + fixtures + golden vectors
├── docs/                       ← dokumentasi proyek (01–14)
├── testdata/                   ← struk uji nyata (real/, user/, random/)
└── Document/                   ← dokumen kuliah (proposal PBL, SKPL, Panduan ML)
```

---

## Memulai

```bash
cd smart_receipt
flutter pub get
flutter run        # Android / iOS / desktop
```

Menjalankan pengujian:

```bash
cd smart_receipt && flutter test        # port Dart + paritas
cd ML && python3 -m pytest tests/ -q    # rujukan Python
```

Melatih ulang pipeline Python dari nol: lihat
[07 — Build & Rilis](docs/07-build-rilis.md#5-melatih-ulang-pipeline-ml)
atau [`ML/README.md`](ML/README.md).

---

## Dokumentasi

| Dokumen | Isi |
|---|---|
| [01 — Ringkasan Proyek](docs/01-ringkasan-proyek.md) | Latar belakang, tujuan, ruang lingkup, metode |
| [02 — Arsitektur Aplikasi](docs/02-arsitektur-aplikasi.md) | Struktur Flutter, alur scan, state, penyimpanan |
| [03 — Pipeline OCR Klasik](docs/03-pipeline-ocr.md) | Praproses → segmentasi → fitur → classifier → decoding |
| [04 — Parser Struk](docs/04-parser-struk.md) | Rekonstruksi baris, ekstraksi item/total, koreksi teks |
| [05 — Klasifikasi Kategori](docs/05-klasifikasi-kategori.md) | TF-IDF + Naive Bayes on-device, taksonomi, fallback |
| [06 — Evaluasi & Pengujian](docs/06-evaluasi-pengujian.md) | Hasil CER/WER, strategi uji, paritas Python↔Dart |
| [07 — Build & Rilis](docs/07-build-rilis.md) | Dependensi, CI iOS, catatan platform |
| [08 — Layar & Lapisan UI](docs/08-layar-ui.md) | Layar, navigasi, tema, widget, model UI/DB |
| [09 — Analitik & Prediksi](docs/09-analitik-prediksi.md) | Agregasi pengeluaran & regresi linear |
| [10 — Praproses Citra Aplikasi](docs/10-praproses-aplikasi.md) | Analisis kualitas, deteksi kertas, variasi retry |
| [11 — Metodologi Pelatihan](docs/11-metodologi-pelatihan.md) | Dataset, augmentasi, training, ekspor model |
| [12 — Keputusan Desain](docs/12-keputusan-desain.md) | 14 keputusan arsitektur beserta alasannya |
| [13 — Glosarium & Peta Kode](docs/13-glosarium-peta-kode.md) | Istilah & panduan "saya ingin mengubah…" |
| [14 — Contoh Per Langkah](docs/14-contoh-struk.md) | Bedah pipeline tahap demi tahap pada struk asli & fixture |

---

## Lisensi Data

Dataset lama (sintetis PBL dan COCO `OCR Struk Belanja` CC BY 4.0) sudah
dihapus dari repo ini; sisa jejaknya hanya di riwayat git.
