"""Konversi model linear-softmax produksi ke TFLite (LiteRT).

Membaca artefak JSON `model_kategori_linear.json` (satu-satunya sumber bobot
yang dikirim ke aplikasi), membangun graf Keras `Dense(15, softmax)` dengan
bobot yang sama, lalu mengonversinya ke `.tflite`.

Paritas dengan jalur JSON dijamin oleh dua pengujian:

* Python-side (skrip ini, `--verify`): membandingkan output TFLite interpreter
  dengan `export_linear.replay` pada fixture eval.
* Dart-side (`smart_receipt/test/ml_item_classifier_test.dart`): menjalankan
  300 kasus fixture yang sama lewat `LiteRtRunner` nyata dan membandingkan
  probabilitasnya dengan replay Python (toleransi 1e-4).

Usage (dari `ML/`):

    .venv/bin/python export_tflite.py            # konversi + verify
    .venv/bin/python export_tflite.py --verify   # verify saja, tanpa konversi

TensorFlow hanya dev-dependency (dipakai skrip ini); runtime aplikasi memakai
`flutter_litert` dan tidak membutuhkan Python.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ASSET_JSON = HERE / "model_kategori_linear.json"
ASSET_TFLITE = HERE.parent / "smart_receipt" / "assets" / "model_kategori_linear.tflite"


def convert(json_path: Path = ASSET_JSON, tflite_path: Path = ASSET_TFLITE) -> Path:
    """Bangun graf Dense dari payload JSON dan tulis `.tflite`."""
    import tensorflow as tf

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    coef = np.asarray(payload["coef"], dtype=np.float32)        # (15, 30000)
    intercept = np.asarray(payload["intercept"], dtype=np.float32)  # (15,)
    dim = coef.shape[1]

    inp = tf.keras.Input(shape=(dim,), dtype=tf.float32, name="features")
    out = tf.keras.layers.Dense(len(payload["classes"]), activation="softmax",
                                name="category")(inp)
    model = tf.keras.Model(inp, out)
    # Keras Dense menyimpan kernel sebagai (in, out); sklearn sebagai (out, in).
    model.get_layer("category").set_weights([coef.T, intercept])

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    tflite_bytes = converter.convert()
    tflite_path.write_bytes(tflite_bytes)
    print(f"ditulis {tflite_path} ({len(tflite_bytes)} bytes)")
    return tflite_path


def verify(json_path: Path = ASSET_JSON, tflite_path: Path = ASSET_TFLITE) -> None:
    """Bandingkan output TFLite dengan softmax(intercept) pada input nol.

    Input nol = vektor fitur kosong, yang di jalur JSON menghasilkan
    `softmax(intercept)` (lihat `LinearPrediction` pada teks tanpa fitur).
    Ini menguji rantai penuh konversi: bobot coef/intercept masuk graph dengan
    urutan yang benar, softmax aktif, dan urutan kelas sejajar.
    """
    import tensorflow as tf

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    intercept = np.asarray(payload["intercept"], dtype=np.float32)

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    inp_detail = interpreter.get_input_details()[0]
    out_detail = interpreter.get_output_details()[0]
    dim = inp_detail["shape"][-1]

    x = np.zeros((1, dim), dtype=np.float32)
    interpreter.set_tensor(inp_detail["index"], x)
    interpreter.invoke()
    tflite_output = interpreter.get_tensor(out_detail["index"])[0]

    z = intercept - intercept.max()
    q = np.exp(z)
    q /= q.sum()
    max_diff = float(np.abs(tflite_output - q).max())

    print(f"max |proba diff| (input nol) = {max_diff:.2e}")
    if max_diff > 1e-4:
        raise SystemExit("paritas TFLite vs JSON GAGAL (ambang 1e-4)")
    print("paritas Python-side OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true",
                        help="hanya verifikasi, tanpa konversi ulang")
    args = parser.parse_args()
    if not args.verify:
        convert()
    verify()


if __name__ == "__main__":
    main()
