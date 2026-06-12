"""
compare_instructions.py

Compare les instructions extraites du fichier .tflite compilé
avec celles capturées via Wireshark.

pour prouver que la capture USB seule suffit pour analyser
les séquences d'opcodes, sans accès au fichier .tflite.

Usage:
    python3 compare_instructions.py
"""

import json
from collections import Counter


# Instructions extraites des fichiers .tflite compilés
TFLITE_FILES = {
    "mobilenet_v2": "output/mobilenet_v2_1.0_224_quant_edgetpu_exe1_instructions.json",
    "efficientnet_s": "output/efficientnet-edgetpu-S_quant_edgetpu_exe1_instructions.json",
    "inception_v1": "output/inception_v1_224_quant_edgetpu_exe1_instructions.json",
}

# Instructions extraites des captures Wireshark (instr0 = frame propre)
WIRESHARK_FILES = {
    "mobilenet_v2": "output_wireshark/mobilenet_v2_usb_instr0_frame975.json",
    "efficientnet_s": "output_wireshark/efficientnet_s_usb_instr0_frame3205.json",
    "inception_v1": "output_wireshark/inception_v1_usb_instr0_frame975.json",
}


def load_instructions(path: str) -> list:
    """Charge les instructions depuis un fichier JSON."""
    with open(path) as f:
        data = json.load(f)
    return data["instructions"]


def print_distribution(instructions: list, source: str):
    """Affiche la distribution des opcodes d'une source."""
    opcodes = [i["opcode"] for i in instructions]
    print(f"\n  [{source}]  {len(instructions)} instructions")

    for op, count in Counter(opcodes).most_common():
        pct = count / len(opcodes) * 100
        print(f"    0x{op:02x} : {count:>4}  ({pct:.1f}%)")

    # le pattern 0x80 → 0xff
    weight_transfers = sum(1 for i in range(len(opcodes) - 1) if opcodes[i] == 0x80 and opcodes[i + 1] == 0xFF)
    print(f"  Transferts de poids (0x80→0xff) : {weight_transfers}")


def compare(model_name: str):
    """Compare les instructions .tflite vs Wireshark pour un modèle."""
    print("=" * 50)
    print(f"Modèle : {model_name}")
    print("=" * 50)

    tflite_instrs = load_instructions(TFLITE_FILES[model_name])
    wireshark_instrs = load_instructions(WIRESHARK_FILES[model_name])

    # Afficher la distribution des deux sources
    print_distribution(tflite_instrs, "tflite   ")
    print_distribution(wireshark_instrs, "wireshark")

    # Comparer opcode par opcode
    total = min(len(tflite_instrs), len(wireshark_instrs))
    matches = sum(1 for a, b in zip(tflite_instrs, wireshark_instrs) if a["opcode"] == b["opcode"])

    print(f"\n  Opcodes identiques : {matches}/{total}  ({matches/total*100:.1f}%)")

    # Afficher le premier opcode différent s'il y en a un
    for i, (a, b) in enumerate(zip(tflite_instrs, wireshark_instrs)):
        if a["opcode"] != b["opcode"]:
            print(f"  Premier diff : index={i}  tflite=0x{a['opcode']:02x}  usb=0x{b['opcode']:02x}")
            break
    else:
        print(" Tous les opcodes sont identiques")


def main():
    for model_name in TFLITE_FILES:
        compare(model_name)


if __name__ == "__main__":
    main()
