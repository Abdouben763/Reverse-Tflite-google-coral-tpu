"""
gen_add.py
----------
Génère un modèle TFLite minimaliste avec une seule opération ADD.

ADD additionne deux tenseurs de même forme élément par élément.

Usage:
    python3 synthetic_models/generators/gen_add.py
"""

import numpy as np
import tensorflow as tf
import os

OUTPUT_PATH = "synthetic_models/tflite/add_only.tflite"

# Ne pas régénérer si le fichier existe déjà
if os.path.exists(OUTPUT_PATH):
    print(f"Déjà existant, ignoré  {OUTPUT_PATH}")
    exit()

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

# Modèle avec une seule opération ADD (deux entrées)
inp1 = tf.keras.Input(shape=(224, 224, 32), name="input_1")
inp2 = tf.keras.Input(shape=(224, 224, 32), name="input_2")
out = tf.keras.layers.Add(name="add")([inp1, inp2])
model = tf.keras.Model(inputs=[inp1, inp2], outputs=out)


def representative_dataset():
    """Données représentatives pour la quantification INT8."""
    for _ in range(100):
        yield [
            np.random.uniform(0, 1, (1, 224, 224, 32)).astype(np.float32),
            np.random.uniform(0, 1, (1, 224, 224, 32)).astype(np.float32),
        ]


# Conversion en TFLite quantifié INT8
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.uint8
converter.inference_output_type = tf.uint8

tflite_model = converter.convert()

with open(OUTPUT_PATH, "wb") as f:
    f.write(tflite_model)

print(f"Généré  {OUTPUT_PATH}  ({len(tflite_model)} bytes)")
