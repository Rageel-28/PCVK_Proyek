#!/usr/bin/env python3
"""
OCR accuracy evaluator for the SmartReceipt app.

Compares what the app actually saved (from its SQLite database) against the
ground truth you record for each real receipt, and reports item-level and
field-level accuracy.

Usage:
  # extract the app DB from a connected phone, then evaluate:
  python3 evaluate_ocr.py --device 4bc104770512 --gt ground_truth.json

  # or evaluate a DB you already copied out:
  python3 evaluate_ocr.py --db /path/to/smart_receipt.db --gt ground_truth.json

The ground-truth file is JSON (see ground_truth_template.json). Each entry is
one scanned receipt; `db_id` links it to the row in the app's `receipts` table.
"""
import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile

APP_PACKAGE = "com.example.smart_receipt"
DB_REL_PATH = "databases/smart_receipt.db"


# --------------------------------------------------------------------------- #
# Fuzzy name matching (OCR mangles names, so exact match is useless)
# --------------------------------------------------------------------------- #
def norm_tokens(name: str, drop_digits: bool = False) -> set:
    s = name.lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    toks = {t for t in s.split() if t}
    if drop_digits:
        toks = {t for t in toks if not t.isdigit()}
    return toks


def items_match(gt_name: str, db_name: str) -> bool:
    """True when a DB item name plausibly corresponds to a ground-truth item."""
    gt_core = norm_tokens(gt_name, drop_digits=True)
    db_core = norm_tokens(db_name, drop_digits=True)
    # Fall back to all tokens if dropping digits leaves nothing.
    if not gt_core:
        gt_core = norm_tokens(gt_name)
    if not db_core:
        db_core = norm_tokens(db_name)
    if not gt_core or not db_core:
        return False
    inter = gt_core & db_core
    union = gt_core | db_core
    jaccard = len(inter) / len(union)
    containment = len(inter) / len(gt_core)
    return jaccard >= 0.4 or containment >= 0.6


# --------------------------------------------------------------------------- #
# Database access
# --------------------------------------------------------------------------- #
def extract_db_from_device(serial: str) -> str:
    """Pull the app's SQLite DB out of the phone into a temp file."""
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
    adb = _find_adb()
    cmd = [adb, "-s", serial, "shell",
           f"run-as {APP_PACKAGE} cat {DB_REL_PATH}"]
    with open(tmp, "wb") as out:
        subprocess.run(cmd, stdout=out, check=True)
    if os.path.getsize(tmp) == 0:
        raise RuntimeError(
            "DB kosong — pastikan app sudah menyimpan minimal 1 struk, "
            "dan USB debugging diizinkan.")
    return tmp


def _find_adb() -> str:
    for cand in (
        os.environ.get("ADB", ""),
        os.path.expanduser("~/Library/Android/sdk/platform-tools/adb"),
        "adb",
    ):
        if cand and (os.path.isabs(cand) or shutil_which(cand)):
            return cand
    raise RuntimeError("adb tidak ditemukan. Set env ADB atau pasang platform-tools.")


def shutil_which(name: str) -> bool:
    from shutil import which
    return which(name) is not None


def load_db(path: str):
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    return con


def fetch_receipt(con, db_id: int):
    r = con.execute(
        "SELECT id, store_name, transaction_date, total_amount, payment_method "
        "FROM receipts WHERE id=?", (db_id,)).fetchone()
    if r is None:
        return None, []
    tx = con.execute(
        "SELECT item_name, quantity, unit_price, total_price "
        "FROM transactions WHERE receipt_id=? ORDER BY id", (db_id,)).fetchall()
    return r, tx


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def evaluate_one(gt: dict, con) -> dict:
    db_id = gt["db_id"]
    receipt, tx = fetch_receipt(con, db_id)
    if receipt is None:
        return {"db_id": db_id, "missing": True}

    result = {"db_id": db_id, "missing": False}

    # Field-level
    result["total_match"] = abs(int(gt.get("total", 0)) - int(receipt["total_amount"])) <= 1
    result["store_match"] = items_match(gt.get("store", ""), receipt["store_name"] or "")
    gt_date = (gt.get("date") or "")[:10]
    db_date = (receipt["transaction_date"] or "")[:10]
    result["date_match"] = bool(gt_date) and gt_date == db_date

    # Item-level (fuzzy name matching)
    gt_items = gt.get("items", [])
    db_names = [t["item_name"] for t in tx]

    detected = 0
    missed = []
    for gi in gt_items:
        name = gi.get("name", "")
        if any(items_match(name, dn) for dn in db_names):
            detected += 1
        else:
            missed.append(name)

    # False positives: DB items that match no ground-truth item.
    false_pos = 0
    for dn in db_names:
        if not any(items_match(gi.get("name", ""), dn) for gi in gt_items):
            false_pos += 1

    n_gt = len(gt_items)
    n_db = len(db_names)
    result["n_gt_items"] = n_gt
    result["n_db_items"] = n_db
    result["items_detected"] = detected
    result["items_missed"] = missed
    result["false_positives"] = false_pos
    result["item_recall"] = (detected / n_gt) if n_gt else 0.0
    result["item_precision"] = (detected / (detected + false_pos)) if (detected + false_pos) else 0.0
    return result


def main():
    ap = argparse.ArgumentParser(description="Evaluate SmartReceipt OCR accuracy.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--device", help="adb serial of the phone with the app")
    src.add_argument("--db", help="path to a copied smart_receipt.db")
    ap.add_argument("--gt", required=True, help="ground-truth JSON file")
    args = ap.parse_args()

    if args.device:
        db_path = extract_db_from_device(args.device)
    else:
        db_path = args.db

    with open(args.gt, encoding="utf-8") as f:
        gt_data = json.load(f)
    gts = gt_data.get("receipts", [])
    if not gts:
        print("Ground truth kosong — isi ground_truth.json dulu.")
        sys.exit(1)

    con = load_db(db_path)
    results = [evaluate_one(g, con) for g in gts]
    con.close()
    if args.device:
        os.unlink(db_path)

    # ---- report ----
    print("=" * 62)
    print("HASIL EVALUASI AKURASI OCR — SmartReceipt")
    print("=" * 62)

    valid = [r for r in results if not r.get("missing")]
    missing = [r for r in results if r.get("missing")]

    for r in results:
        if r.get("missing"):
            print(f"\n[db_id {r['db_id']}]  TIDAK ADA di database")
            continue
        print(f"\n[db_id {r['db_id']}]")
        print(f"  Total  cocok: {'YA' if r['total_match'] else 'TIDAK'}")
        print(f"  Toko   cocok: {'YA' if r['store_match'] else 'TIDAK'}")
        print(f"  Tanggal cocok: {'YA' if r['date_match'] else 'TIDAK'}")
        print(f"  Item   terbaca: {r['items_detected']}/{r['n_gt_items']} "
              f"(recall {r['item_recall']*100:.0f}%, "
              f"precision {r['item_precision']*100:.0f}%)")
        if r["items_missed"]:
            print(f"  Item terlewat: {', '.join(r['items_missed'])}")
        if r["false_positives"]:
            print(f"  Item palsu (halusinasi): {r['false_positives']}")

    if valid:
        n = len(valid)
        avg_recall = sum(r["item_recall"] for r in valid) / n
        avg_prec = sum(r["item_precision"] for r in valid) / n
        tot_ok = sum(1 for r in valid if r["total_match"])
        store_ok = sum(1 for r in valid if r["store_match"])
        date_ok = sum(1 for r in valid if r["date_match"])
        print("\n" + "=" * 62)
        print(f"RINGKASAN ({n} struk)")
        print("=" * 62)
        print(f"  Item recall   (rata-rata) : {avg_recall*100:.1f}%")
        print(f"  Item precision(rata-rata) : {avg_prec*100:.1f}%")
        print(f"  Total benar               : {tot_ok}/{n} ({tot_ok/n*100:.0f}%)")
        print(f"  Toko benar                : {store_ok}/{n} ({store_ok/n*100:.0f}%)")
        print(f"  Tanggal benar             : {date_ok}/{n} ({date_ok/n*100:.0f}%)")
    if missing:
        print(f"\nCatatan: {len(missing)} entri ground truth tidak ditemukan di DB.")


if __name__ == "__main__":
    main()
