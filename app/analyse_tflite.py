"""
analyse_tflite.py

Extrait les instructions du chip depuis un fichier _edgetpu.tflite compilé.

Le fichier .tflite compilé contient un format propriétaire appelé DWN1.
Ce format contient deux exécutables :
  - Executable[0] : instructions d'exécution (EXECUTION_ONLY)
  - Executable[1] : instructions de chargement des poids (PARAMETER_CACHING)

Ce script extrait les instructions de chaque exécutable et les sauvegarde en JSON.

Usage:
    python3 analyse_tflite.py <fichier_edgetpu.tflite>
    python3 analyse_tflite.py <fichier_edgetpu.tflite> -o <dossier_sortie>
"""

import os
import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from platforms.darwinn.Package import Package
from platforms.darwinn.MultiExecutable import MultiExecutable
from platforms.darwinn.Executable import Executable


# Types d'exécutables DWN1
EXECUTABLE_TYPES = {
    1: "PARAMETER_CACHING",  # contient les poids du modèle
    2: "EXECUTION_ONLY",  # contient les instructions d'exécution
}


def load_tflite(path: str) -> bytes:
    """Lit un fichier .tflite et retourne son contenu en bytes."""
    with open(path, "rb") as f:
        return f.read()


def find_dwn1(tflite_bytes: bytes) -> bytes:
    """
    Localise le header DWN1 dans le fichier .tflite compilé.

    Le compilateur Edge TPU embarque le format DWN1 dans le champ
    custom_options de l'opération edgetpu-custom-op. On le trouve
    en cherchant la signature 'DWN1' dans les bytes du fichier.
    """
    index = tflite_bytes.find(b"DWN1")

    if index < 0:
        raise ValueError("Signature DWN1 introuvable")

    # Le header DWN1 commence 4 bytes avant la signature
    start = index - 4
    return tflite_bytes[start:]


def parse_dwn1(dwn1_bytes: bytes):
    """
    Parse le format DWN1 et retourne la liste des exécutables.

    DWN1 est un FlatBuffer qui contient un Package, lui-même
    contenant un MultiExecutable avec plusieurs Executable.
    """
    pkg = Package.GetRootAs(bytearray(dwn1_bytes), 0)

    # Récupérer les bytes du MultiExecutable
    me_bytes = bytes(pkg.SerializedMultiExecutable(i) for i in range(pkg.SerializedMultiExecutableLength()))

    me = MultiExecutable.GetRootAs(bytearray(me_bytes), 0)

    # Retourner la liste des exécutables
    executables = [
        Executable.GetRootAs(bytearray(me.SerializedExecutables(i)), 0) for i in range(me.SerializedExecutablesLength())
    ]

    return executables


def extract_instructions(exe) -> list:
    """
    Extrait les instructions d'un exécutable.

    Chaque instruction fait exactement 16 bytes (128 bits).
    Le premier byte de chaque instruction est l'opcode.
    """
    instructions = []

    for bs_index in range(exe.InstructionBitstreamsLength()):
        bs = exe.InstructionBitstreams(bs_index)
        raw = bytes(bs.BitstreamAsNumpy())

        # Découper le bitstream en blocs de 16 bytes
        for i in range(len(raw) // 16):
            offset = i * 16
            block = raw[offset : offset + 16]
            instructions.append(
                {
                    "index": i,
                    "offset": offset,
                    "opcode": block[0],  # premier byte = opcode
                    "hex": block.hex(),  # 16 bytes en hexadécimal
                }
            )

    return instructions


def save_instructions(instructions: list, exe_index: int, output_path: str):
    """Sauvegarde les instructions en JSON"""

    if os.path.exists(output_path):
        print("  Déjà existant")
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    result = {
        "exe_index": exe_index,
        "total_instructions": len(instructions),
        "total_bytes": len(instructions) * 16,
        "instructions": instructions,
    }

    if exe_index == 1:
        with open(output_path, "w") as f:
            json.dump(result, f, indent=2)

        print(f"  Sauvegardé dans  {output_path}")


def process(tflite_path: str, output_dir: str):
    """Pipeline complet : charge le .tflite, extrait et sauvegarde les instructions."""
    model_name = Path(tflite_path).stem

    print(f"\n{'='*50}")
    print(f"Modèle : {model_name}")
    print(f"{'='*50}")

    # 1. Charger le fichier
    tflite = load_tflite(tflite_path)

    # 2. Trouver et parser le DWN1
    dwn1 = find_dwn1(tflite)
    executables = parse_dwn1(dwn1)

    print(f"{len(executables)} exécutables trouvés")

    # 3. Extraire et sauvegarder les instructions de chaque exécutable
    for i, exe in enumerate(executables):
        exe_type = EXECUTABLE_TYPES.get(exe.Type(), f"TYPE_{exe.Type()}")
        instructions = extract_instructions(exe)

        print(f"\nExecutable[{i}] — {exe_type}")
        print(f"  {len(instructions)} instructions ({len(instructions) * 16} bytes)")

        output_path = os.path.join(output_dir, f"{model_name}_exe{i}_instructions.json")
        save_instructions(instructions, i, output_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "tflite",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default="output",
    )

    args = parser.parse_args()
    process(args.tflite, args.output_dir)


if __name__ == "__main__":
    main()
