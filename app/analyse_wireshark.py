"""
analyse_wireshark.py

Extrait les instructions TPU depuis une capture Wireshark USB.

Contexte :
  La Coral Edge TPU reçoit ses données via USB en bulk transfers.
  Chaque transfert commence par un header de 8 bytes :
    - bytes 0-3 : taille du payload (little-endian)
    - bytes 4-7 : tag qui identifie le type de transfert
  Le tag 0x00000000 correspond aux transferts d'instructions TPU.

Usage:
    python3 analyse_wireshark.py
"""

import json
import struct
import os

# Modèles et leurs captures Wireshark
MODELS = {
    "mobilenet_v2": "data/Captured/mobilenet_v2_1/wireshark.json",
    "efficientnet_s": "data/Captured/efficientnet_S/wireshark.json",
    "inception_v1": "data/Captured/inception_v1/wireshark.json",
}

# Tag qui identifie les transferts d'instructions TPU
INSTRUCTION_TAG = 0x00000000

OUTPUT_DIR = "output_wireshark"


def load_wireshark(path: str) -> list:
    """Charge le fichier JSON exporté depuis Wireshark."""
    with open(path) as f:
        return json.load(f)


def get_payload_hex(layers: dict) -> str:
    """Extrait les bytes USB d'un paquet sous forme de string hexadécimale."""
    # les bytes sont stocker dans deux champs différents
    raw = layers.get("usb.capdata_raw")
    if isinstance(raw, list) and raw:
        return raw[0].replace(":", "").replace(" ", "")

    cap = layers.get("usb.capdata")
    if isinstance(cap, str) and cap:
        return cap.replace(":", "").replace(" ", "")

    return ""


def filter_host_to_tpu(packets: list) -> list:
    """
    Filtre les paquets USB allant de l'hôte vers le TPU.
    """
    result = []
    for pkt in packets:
        layers = pkt.get("_source", {}).get("layers", {})
        usb = layers.get("usb", {})

        # Garde uniquement les paquets sortants EP0x01
        if usb.get("usb.endpoint_address") != "0x01":
            continue

        result.append(
            {
                "frame": int(layers["frame"]["frame.number"]),
                "urb_len": int(usb.get("usb.urb_len", 0)),
                "hex": get_payload_hex(layers),
            }
        )

    return result


def reconstruct_transfers(packets: list) -> list:
    """
    Reconstruit les transferts complets depuis les paquets USB.

    Chaque transfert commence par un paquet header de 8 bytes :
      - 4 bytes : taille totale du payload à suivre
      - 4 bytes : tag qui identifie le type de transfert

    """
    transfers = []
    i = 0

    while i < len(packets):
        pkt = packets[i]

        # Un header fait exactement 8 bytes
        if pkt["urb_len"] != 8 or not pkt["hex"]:
            i += 1
            continue

        # Lire le header : taille + tag
        header = bytes.fromhex(pkt["hex"][:16])
        size = struct.unpack_from("<I", header, 0)[0]
        tag = struct.unpack_from("<I", header, 4)[0]

        # Collecter les paquets suivants jusqu'à avoir 'size' bytes
        payload_chunks = []
        captured = 0
        j = i + 1

        while j < len(packets) and captured < size:
            next_pkt = packets[j]

            # Arrêter si on tombe sur un nouveau header
            if next_pkt["urb_len"] == 8 and next_pkt["hex"]:
                break

            if next_pkt["hex"]:
                remaining = size - captured
                take = min(len(next_pkt["hex"]) // 2, remaining)
                payload_chunks.append(next_pkt["hex"][: take * 2])
                captured += take

            j += 1

        transfers.append(
            {
                "frame": pkt["frame"],
                "size": size,
                "tag": tag,
                "captured": captured,
                "complete": captured == size,
                "chunks": payload_chunks,
            }
        )

        i = j

    return transfers


def save_instructions(transfers: list, model_name: str):
    """
    Sauvegarde les transferts d'instructions (tag=0x00000000) en JSON.

    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Garder uniquement les transferts d'instructions
    instruction_transfers = [t for t in transfers if t["tag"] == INSTRUCTION_TAG]

    for idx, transfer in enumerate(instruction_transfers):
        # Reconstituer le payload complet
        raw = b"".join(bytes.fromhex(chunk) for chunk in transfer["chunks"])

        # Découper en instructions de 16 bytes
        instructions = [
            {
                "index": i,
                "offset": i * 16,
                "opcode": raw[i * 16],
                "hex": raw[i * 16 : i * 16 + 16].hex(),
            }
            for i in range(len(raw) // 16)
        ]

        result = {
            "source": "wireshark",
            "model": model_name,
            "frame": transfer["frame"],
            "tag": f"0x{transfer['tag']:08x}",
            "size_declared": transfer["size"],
            "captured_bytes": transfer["captured"],
            "complete": transfer["complete"],
            "total_instructions": len(instructions),
            "instructions": instructions,
        }

        filename = f"{model_name}_usb_instr{idx}_frame{transfer['frame']}.json"
        filepath = os.path.join(OUTPUT_DIR, filename)

        with open(filepath, "w") as f:
            json.dump(result, f, indent=2)

        print(f"  Sauvegardé → {filepath}  ({len(instructions)} instructions, complet={transfer['complete']})")


def main():
    for model_name, wireshark_path in MODELS.items():
        print(f"Modèle : {model_name}")

        packets = load_wireshark(wireshark_path)
        host_pkts = filter_host_to_tpu(packets)
        transfers = reconstruct_transfers(host_pkts)

        print(f"Paquets total     : {len(packets)}")
        print(f"Paquets EP1 OUT   : {len(host_pkts)}")
        print(f"Transferts trouvés: {len(transfers)}\n")

        save_instructions(transfers, model_name)


if __name__ == "__main__":
    main()
