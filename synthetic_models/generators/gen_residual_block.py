"""
gen_residual_block.py

Génère un modèle TFLite minimaliste avec un residual block (Conv2D + ADD).

Un residual block combine une Conv2D avec une skip connection (ADD).

"""

import numpy as np
import tensorflow as tf
import os

OUTPUT_PATH = "synthetic_models/tflite/residual_block_only.tflite"

if os.path.exists(OUTPUT_PATH):
    print(f"Déjà existant, ignoré {OUTPUT_PATH}")
    exit()

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

# Residual block : Conv2D + skip connection (ADD avec l'entrée)
inp = tf.keras.Input(shape=(224, 224, 32), name="input")
x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(inp)
out = tf.keras.layers.Add()([x, inp])
model = tf.keras.Model(inputs=inp, outputs=out)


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

print(f"Généré  {OUTPUT_PATH}  ({len(tflite_model)} bytes)")
