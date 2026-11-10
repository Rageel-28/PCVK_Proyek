# Evaluasi Akurasi OCR — SmartReceipt

Harness untuk mengukur akurasi OCR app (ML Kit) pada **struk asli**, dengan
membandingkan apa yang tersimpan di database app terhadap **ground truth**
(isi asli struk yang Anda catat).

## Kenapa ini penting

OCR thermal tidak akan 100% (batasan fisik: kertas pudar, font kecil, karakter
menyatu). Yang dinilai adalah **seberapa akurat** sistem Anda + bagaimana
menanganinya. Angka yang terukur = defensible di laporan.

## Alur kerja

1. **Scan** 10–20 struk asli via app (minimarket, kondisi normal).
2. **Catat ground truth** tiap struk di `ground_truth.json`
   (salin dari `ground_truth_template.json`).
3. **Jalankan** skrip evaluator — ia menarik DB dari HP, membandingkan,
   dan mencetak akurasi.

## Cara pakai

### A. Langsung dari HP (paling praktis)
```bash
# pastikan HP tercolok + USB debugging aktif
adb devices                       # catat serial, mis. 4bc104770512
python3 evaluate_ocr.py --device 4bc104770512 --gt ground_truth.json
```

### B. Dari salinan DB
```bash
# ekstrak DB sekali:
adb shell "run-as com.example.smart_receipt cat databases/smart_receipt.db" > smart_receipt.db
python3 evaluate_ocr.py --db smart_receipt.db --gt ground_truth.json
```

## Format ground truth

Satu entri per struk yang di-scan. `db_id` = id baris di tabel `receipts`
app (urutan scan: struk pertama = 1, dst — bisa dicek via `adb`).

```json
{
  "receipts": [
    {
      "db_id": 1,
      "store": "Indomaret",
      "date": "2016-09-14",
      "total": 33900,
      "items": [
        { "name": "ROTI KRIM KEJU", "qty": 4, "price": 4500 },
        { "name": "CAFELA ESPRESSO 200ML", "qty": 1, "price": 3500 }
      ]
    }
  ]
}
```

Isi `name`/`qty`/`price`/`total` dengan **isi ASLI struk** (bukan hasil OCR).
Matching item memakai fuzzy (OCR merusak nama), jadi tulis nama produknya
saja, tidak perlu persis.

## Metrik yang dilaporkan

| Metrik | Arti |
|---|---|
| **Item recall** | dari item asli struk, berapa yang terbaca app |
| **Item precision** | dari item yang dilaporkan app, berapa yang benar (bukan halusinasi) |
| **Total benar** | total app == total asli struk |
| **Toko benar** | nama toko terbaca benar |
| **Tanggal benar** | tanggal transaksi terbaca benar |

## Contoh hasil (struk Indomaret 2016, kertas pudar)

```
Item terbaca: 4/5 (recall 80%, precision 100%)
Item terlewat: CAFELA ESPRESSO 200ML
Total/Toko/Tanggal: 100%
```

Struk 2016 = kasus terburuk (pudar 10 tahun). Untuk struk **baru**, recall
akan jauh lebih tinggi — scan beberapa struk segar untuk angka normalnya.

## Tips agar angka representatif

- Campur: struk baru (segar) + beberapa yang sudah agak pudar.
- Variasikan toko (Indomaret, Alfamart, warung).
- Minimal 10 struk agar rata-ratanya bermakna.
- Catat kondisi tiap struk (segar/pudar/melingkung) untuk analisis di laporan.
