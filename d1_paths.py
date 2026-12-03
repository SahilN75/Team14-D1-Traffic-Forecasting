
import os
from pathlib import Path


def get_data_path(root=None):
    base = Path(root).resolve() if root else Path(__file__).resolve().parent
    configured = os.environ.get("METR_LA_PATH")

    path = Path(configured).expanduser() if configured else base / "data" / "metr-la.h5"

    if not path.is_absolute():
        path = base / path

    return path.resolve()
