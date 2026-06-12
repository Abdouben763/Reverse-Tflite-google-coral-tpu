"""
gen_conv2d.py

Génère un modèle TFLite minimaliste avec une seule opération Conv2D.

Ce modèle synthétique est utilisé pour identifier les opcodes TPU

"""

import numpy as np
import tensorflow as tf
import os

OUTPUT_PATH = "synthetic_models/tflite/conv2d.tflite"

if os.path.exists(OUTPUT_PATH):
    print(f"Déjà existant, ignoré → {OUTPUT_PATH}")
    exit()

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

# Modèle avec une seule Conv2D
inp = tf.keras.Input(shape=(224, 224, 3), name="input")
x = tf.keras.layers.Conv2D(filters=32, kernel_size=3, padding="same", activation="relu", name="conv2d")(inp)
model = tf.keras.Model(inputs=inp, outputs=x)


def representative_dataset():
    """Données représentatives pour la quantification INT8."""
    for _ in range(100):
        yield [np.random.uniform(0, 1, (1, 224, 224, 3)).astype(np.float32)]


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

print(f"Généré → {OUTPUT_PATH}  ({len(tflite_model)} bytes)")
