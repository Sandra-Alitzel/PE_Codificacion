from pathlib import Path
import numpy as np


def load_distance_matrix(csv_path: str) -> np.ndarray:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {csv_path}")
    return np.loadtxt(path, delimiter=",", skiprows=1)