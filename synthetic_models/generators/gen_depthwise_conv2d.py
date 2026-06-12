"""
gen_depthwise_conv2d.py

Génère un modèle TFLite minimaliste avec une seule opération DepthwiseConv2D.

"""

import numpy as np
import tensorflow as tf
import os

OUTPUT_PATH = "synthetic_models/tflite/depthwise_conv2d_only.tflite"

if os.path.exists(OUTPUT_PATH):
    print(f"Déjà existant, {OUTPUT_PATH}")
    exit()

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

# Modèle avec une seule DepthwiseConv2D
inp = tf.keras.Input(shape=(224, 224, 32), name="input")
x = tf.keras.layers.DepthwiseConv2D(kernel_size=3, padding="same", activation="relu", name="depthwise_conv2d")(inp)
model = tf.keras.Model(inputs=inp, outputs=x)


def representative_dataset():
    """Données représentatives pour la quantification INT8."""
    for _ in range(100):
        yield [np.random.uniform(0, 1, (1, 224, 224, 32)).astype(np.float32)]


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

print(f"Généré -> {OUTPUT_PATH}  ({len(tflite_model)} bytes)")
