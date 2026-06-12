"""
analyse_bin.py
- Charge les poids bruts INT8 capturés (model_parameters.bin)
- Calcule des statistiques globales
- Détecte les blocs par variance pour estimer la structure du modèle
"""

import numpy as np

BIN_PATH = "data/Captured/mobilenet_v2_1/model_parameters.bin"
BLOCK_SIZE = 256  # taille d'un bloc d'analyse


# --- chargement ---


def load_bin(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        data = f.read()
    return np.frombuffer(data, dtype=np.int8)


# --- statistiques globales ---


def global_stats(arr: np.ndarray) -> dict:
    return {
        "total_bytes": len(arr),
        "estimated_params": len(arr),  # 1 param = 1 byte INT8
        "min": int(arr.min()),
        "max": int(arr.max()),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
    }


def detect_blocks(arr: np.ndarray, block_size: int = BLOCK_SIZE, threshold_factor: float = 2.0) -> dict:
    """
    Divise les poids en blocs et calcule la variance de chacun.
    Les blocs avec une variance > moyenne * threshold_factor sont des frontières potentielles de layers.
    """
    n_blocks = len(arr) // block_size
    blocks = arr[: n_blocks * block_size].reshape(n_blocks, block_size)
    variances = np.var(blocks, axis=1)

    threshold = variances.mean() * threshold_factor
    boundary_indices = np.where(variances > threshold)[0].tolist()

    return {
        "n_blocks": n_blocks,
        "block_size": block_size,
        "variance_mean": float(variances.mean()),
        "variance_std": float(variances.std()),
        "n_boundaries": len(boundary_indices),
        "boundary_block_indices": boundary_indices,
    }


def main():
    arr = load_bin(BIN_PATH)
    stats = global_stats(arr)
    print("=== Statistiques globales ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    blocks = detect_blocks(arr)
    print("\n=== Détection de blocs ===")
    for k, v in blocks.items():
        if k != "boundary_block_indices":
            print(f"  {k}: {v}")
    print(f"  premiers blocs frontières: {blocks['boundary_block_indices'][:10]}")


if __name__ == "__main__":
    main()
