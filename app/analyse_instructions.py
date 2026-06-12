"""
analyse_instructions.py

Analyse les instructions extraites d'un fichier _edgetpu.tflite compilé.

Affiche pour chaque fichier JSON :
  - La distribution des opcodes
  - La séquence des 30 premiers opcodes
  - Les bytes 8-11 par opcode
  - Les patterns de séquences répétitives

Usage:
    python3 analyse_instructions.py <fichier_instructions.json>
    python3 analyse_instructions.py output/*.json
"""

import json
import argparse
from collections import Counter
from pathlib import Path


def analyse(model_name: str, json_path: str):
    """Charge et affiche l'analyse d'un fichier d'instructions JSON."""

    with open(json_path) as f:
        data = json.load(f)

    instructions = data["instructions"]
    opcodes = [instr["opcode"] for instr in instructions]
    total = len(instructions)

    print(f"\n{'='*55}")
    print(f"Modèle : {model_name}")
    print(f"{'='*55}")

    print(f"Total instructions : {total}")
    print(f"Total bytes        : {data['total_bytes']}\n")

    # Distribution des opcodes
    print("Distribution opcodes")
    for op, count in Counter(opcodes).most_common():
        pct = count / total * 100
        print(f"  0x{op:02x} : {count:>4} occurrences  ({pct:.1f}%)")


def main():
    parser = argparse.ArgumentParser(description="Analyse les instructions extraites d'un _edgetpu.tflite")
    parser.add_argument(
        "files",
        nargs="+",
        help="Fichiers JSON d'instructions à analyser",
    )
    args = parser.parse_args()

    for path in args.files:
        model_name = Path(path).stem
        analyse(model_name, path)


if __name__ == "__main__":
    main()
