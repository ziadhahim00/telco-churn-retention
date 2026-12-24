"""Save and load the trained bundle. A joblib file can run code when loaded, so only a file that matches its manifest is opened."""
import hashlib
import json
from pathlib import Path

import joblib
import sklearn

from . import __version__

DEFAULT_MODEL = Path("models") / "retention_v1.joblib"


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest_path(path) -> Path:
    return Path(path).with_suffix(".manifest.json")


def save_bundle(bundle: dict, path, **info) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(bundle["segmenter"].km, "labels_"):
        del bundle["segmenter"].km.labels_            # per-customer training labels are not needed for scoring
    joblib.dump(bundle, path, compress=3)
    m = {"version": __version__, "file": path.name, "sha256": sha256(path), "scikit_learn": sklearn.__version__, **info}
    manifest_path(path).write_text(json.dumps(m, indent=2) + "\n")
    return m


def load_bundle(path=DEFAULT_MODEL) -> dict:
    path = Path(path)
    if not path.exists() or not manifest_path(path).exists():
        raise FileNotFoundError(f"{path} or its manifest is missing. Create it with: churn-retention train")
    m = json.loads(manifest_path(path).read_text())
    if sha256(path) != m["sha256"]:
        raise ValueError(f"{path} does not match its manifest")
    if sklearn.__version__ != m["scikit_learn"]:
        raise RuntimeError(f"the model needs scikit-learn {m['scikit_learn']}, found {sklearn.__version__}")
    return joblib.load(path)
