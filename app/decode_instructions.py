"""
decode_instructions.py

Décode les instructions Beagle 16-bytes en champs lisibles.


La structure des champs vient du dépôt geohot/edgetpuxray (decompiler.py).

  Champs principaux :
    - branch      : contrôle de flux (START, HALT, END)
    - s_op        : opération scalaire (ADD, MOV)
    - v_op        : opération vecteur (DMA, USB_ACT)
    - imm_scalar  : valeur immédiate 32 bits (adresse ou taille, patchée par le runtime)
    - imm_size    : taille immédiate 12 bits
    - vs_reg      : registre vecteur = numéro du tile TPU actif

"""

import json
import os
import sys
from construct import BitStruct, BitsInteger

# Structure des 128 bits d'une instruction Beagle
INSTRUCTION_STRUCT = BitStruct(
    "unk_3" / BitsInteger(18),  # bits réservés / inconnus
    "vs_reg_w" / BitsInteger(5),  # registre vecteur destination
    "v_op_2" / BitsInteger(3),  # opération vecteur secondaire
    "imm_scalar" / BitsInteger(32),  # valeur immédiate 32 bits (adresse mémoire ou taille)
    "s_y" / BitsInteger(5),  # registre source Y (scalaire)
    "s_x" / BitsInteger(5),  # registre destination X (scalaire)
    "s_op" / BitsInteger(6),  # opération scalaire (ADD, MOV, etc.)
    "vs_reg" / BitsInteger(5),  # registre vecteur = tile TPU actif
    "v_cmd" / BitsInteger(5),  # commande vecteur
    "v_offset" / BitsInteger(8),  # décalage vecteur
    "v_op" / BitsInteger(5),  # opération vecteur principale
    "imm_size" / BitsInteger(12),  # taille immédiate
    "vs_reg_v1" / BitsInteger(5),  # registre vecteur V1
    "enable_vector" / BitsInteger(2),  # active l'opération vecteur
    "enable_scalar" / BitsInteger(1),  # active l'opération scalaire
    "branch" / BitsInteger(5),  # contrôle de flux (START/HALT/END)
    "unk_0" / BitsInteger(1),  # bit inconnu
    "yes_pred" / BitsInteger(1),  # prédication
    "pred_reg" / BitsInteger(3),  # registre de prédication
    "gate" / BitsInteger(1),  # condition d'exécution
)

# Noms des opérations scalaires (s_op & 0xF)
# Source : geohot/edgetpuxray/decompiler.py
SCALAR_OPS = [
    "NOP",
    "ADD",
    "SUB",
    "AND",
    "ORR",
    "XOR",
    "SHL",
    "SHR",
    "ASR",
    "EQ",
    "NEQ",
    "GT",
    "ULT",
    "GEQ",
    "GES",
    "MOV",
]

# instructions extraites des captures Wireshark
MODELS = {
    "mobilenet_v2": "output_wireshark/mobilenet_v2_usb_instr0_frame975.json",
    "efficientnet_s": "output_wireshark/efficientnet_s_usb_instr0_frame3205.json",
    "inception_v1": "output_wireshark/inception_v1_usb_instr0_frame975.json",
}

OUTPUT_DIR = "output_decoded"


def decode_instruction(hex_str: str) -> dict:
    """
    Décode une instruction de 16 bytes

    Les bytes sont inversés Beagle
    stocke les instructions en little-endian.
    """
    raw = bytes.fromhex(hex_str)

    # Inverser les bytes (little-endian -> big-endian)
    fields = INSTRUCTION_STRUCT.parse(raw[::-1])

    # Nom de l'opération scalaire
    s_op_name = SCALAR_OPS[fields.s_op & 0xF] if (fields.s_op & 0xF) < len(SCALAR_OPS) else "UNK"

    if fields.s_op & 0x20:
        s_op_name += "I"

    # Label de l'opération vecteur
    if fields.v_op == 0xC:
        v_op_label = "USB_ACT"  # signal de fin d'exécution vers l'hôte
    else:
        v_op_label = f"0x{fields.v_op:x}"

    # Label du contrôle de flux
    # Valeurs tirées de decompiler.py : 0x3c>>1=START, 0x2>>1=HALT, 0x3e>>1=END
    if fields.branch == (0x3C >> 1):
        branch_label = "START"
    elif fields.branch == (0x2 >> 1):
        branch_label = "HALT"
    elif fields.branch == (0x3E >> 1):
        branch_label = "END"
    else:
        branch_label = None

    return {
        "branch": fields.branch,
        "branch_label": branch_label,
        # Opération scalaire
        "enable_scalar": fields.enable_scalar,
        "s_op_name": s_op_name,
        "s_x": fields.s_x,
        "s_y": fields.s_y,
        "imm_scalar_hex": f"0x{fields.imm_scalar:08x}",
        # Opération vecteur
        "enable_vector": fields.enable_vector,
        "v_op_label": v_op_label,
        "vs_reg": fields.vs_reg,
        "imm_size_hex": f"0x{fields.imm_size:03x}",
    }


def decode_model(model_name: str, filepath: str) -> dict:
    """Décode toutes les instructions d'un modèle."""
    with open(filepath) as f:
        data = json.load(f)

    decoded_instructions = []
    for instr in data["instructions"]:
        fields = decode_instruction(instr["hex"])
        decoded_instructions.append(
            {
                "index": instr["index"],
                "offset": instr["offset"],
                "opcode": hex(instr["opcode"]),
                "hex": instr["hex"],
                "fields": fields,
            }
        )

    return {
        "model": model_name,
        "source": filepath,
        "frame": data.get("frame"),
        "total": len(decoded_instructions),
        "instructions": decoded_instructions,
    }


def print_summary(result: dict):
    """Affiche un résumé tabulaire des instructions décodées."""
    print(("=" * 50))
    print(f"Modèle : {result['model']}  (frame {result['frame']})")
    print(("=" * 50))

    for instr in result["instructions"]:
        f = instr["fields"]
        branch = f["branch_label"] or (f"0x{f['branch']:x}" if f["branch"] else "-")
        s_op = f["s_op_name"] if f["enable_scalar"] else "-"
        v_op = f["v_op_label"] if f["enable_vector"] else "-"
        imm_s = f["imm_scalar_hex"] if f["enable_scalar"] else "-"
        tile = str(f["vs_reg"])

        print(f"{instr['index']:>4} {instr['opcode']:>6} {branch:>6} {s_op:>6} {v_op:>8} {imm_s:>12} {tile:>5}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    target = sys.argv[1] if len(sys.argv) > 1 else None
    models = {target: MODELS[target]} if target and target in MODELS else MODELS

    for model_name, filepath in models.items():
        result = decode_model(model_name, filepath)
        print_summary(result)

        out_path = os.path.join(OUTPUT_DIR, f"{model_name}_decoded.json")
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nSauvegarde -> {out_path}")


if __name__ == "__main__":
    main()
