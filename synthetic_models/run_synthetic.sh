#!/bin/bash
# run_synthetic.sh
#
# Pipeline complet pour les modèles synthétiques :
#   1. Génère les modèles TFLite avec Python
#   2. Compile chaque modèle pour Edge TPU avec edgetpu_compiler
#   3. Extrait les instructions avec analyse_tflite.py
#
# Usage :
#   bash synthetic_models/run_synthetic.sh

set -e  

# Dossiers
GENERATORS_DIR="synthetic_models/generators"
TFLITE_DIR="synthetic_models/tflite"
EDGETPU_DIR="synthetic_models/edgetpu"
LOGS_DIR="synthetic_models/logs"
OUTPUT_DIR="output"

# Créer les dossiers de sortie si nécessaire
mkdir -p "$TFLITE_DIR" "$EDGETPU_DIR" "$LOGS_DIR" "$OUTPUT_DIR"

echo "Génération des modèles TFLite"

for generator in "$GENERATORS_DIR"/gen_*.py; do
    echo ""
    echo "→ $(basename $generator)"
    python3 "$generator"
done

echo "Compilation pour Edge TPU"

for tflite in "$TFLITE_DIR"/*.tflite; do
    model_name=$(basename "$tflite" .tflite)
    edgetpu_output="$EDGETPU_DIR/${model_name}_edgetpu.tflite"

    if [ -f "$edgetpu_output" ]; then
        echo "  Déjà compilé, ignoré → $edgetpu_output"
        continue
    fi

    echo ""
    echo "→ Compilation : $model_name"
    edgetpu_compiler \
        --out_dir "$EDGETPU_DIR" \
        --show_operations \
        "$tflite" 2>&1 | tee "$LOGS_DIR/${model_name}_edgetpu.log"
done

echo " Extraction des instructions"

for edgetpu in "$EDGETPU_DIR"/*_edgetpu.tflite; do
    echo ""
    echo "→ Analyse : $(basename $edgetpu)"
    python3 app/analyse_tflite.py "$edgetpu" -o "$OUTPUT_DIR"
done

echo " Instructions sauvegardées dans : $OUTPUT_DIR"
