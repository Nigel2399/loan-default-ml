"""
Simple model registry: every training run is saved as a new version, never overwritten.
models/model.joblib is always a copy of the CURRENT version (what predict.py uses).

models/
├── registry.json          # list of all versions + which one is current
├── model.joblib           # copy of the current version
└── versions/
    ├── v001/  model.joblib  training_report.json  metrics.json
    └── v002/  ...

Commands (from the project root):
    python -m src.registry list          # show all versions
    python -m src.registry use v001      # roll back / switch current version
"""
import json
import shutil
import sys

import joblib

from src.config import load_config, path

cfg = load_config()
MODELS_DIR = path(cfg["model"]["output_path"]).parent
VERSIONS_DIR = MODELS_DIR / "versions"
REGISTRY_FILE = MODELS_DIR / "registry.json"
CURRENT_MODEL = path(cfg["model"]["output_path"])
CURRENT_METRICS = path(cfg["reports"]["metrics"])


def _load() -> dict:
    if REGISTRY_FILE.exists():
        return json.loads(REGISTRY_FILE.read_text())
    return {"current": None, "versions": []}


def _save(reg: dict):
    REGISTRY_FILE.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_FILE.write_text(json.dumps(reg, indent=2))


def save_new_version(model, report: dict) -> str:
    """Called by train.py: store model + report as the next version and make it current."""
    reg = _load()
    version = f"v{len(reg['versions']) + 1:03d}"
    folder = VERSIONS_DIR / version
    folder.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, folder / "model.joblib")
    (folder / "training_report.json").write_text(json.dumps(report, indent=2))

    reg["versions"].append({
        "version": version,
        "trained_at": report["trained_at"],
        "winner": report["winner"],
        "calibrated": report.get("calibrated", False),
        "cv_score": report["candidates"][report["winner"]]["best_cv_score"],
        "test_roc_auc": None,                       # filled in by evaluate.py
    })
    reg["current"] = version
    _save(reg)

    shutil.copy(folder / "model.joblib", CURRENT_MODEL)
    return version


def attach_metrics(metrics: dict):
    """Called by evaluate.py: store test results with the current version."""
    reg = _load()
    version = reg["current"]
    if version is None:
        return
    (VERSIONS_DIR / version / "metrics.json").write_text(json.dumps(metrics, indent=2))
    for v in reg["versions"]:
        if v["version"] == version:
            v["test_roc_auc"] = metrics["tuned_threshold"]["roc_auc"]
    _save(reg)


def list_versions():
    reg = _load()
    if not reg["versions"]:
        print("No versions yet - run python -m src.train")
        return
    print(f"{'':2}{'version':8}{'trained_at':21}{'model':22}{'calib':7}{'cv_auc':8}{'test_auc':8}")
    for v in reg["versions"]:
        mark = "* " if v["version"] == reg["current"] else "  "
        print(f"{mark}{v['version']:8}{v['trained_at']:21}{v['winner']:22}{str(v['calibrated']):7}"
              f"{v['cv_score']:<8}{str(v['test_roc_auc']):8}")
    print("\n* = current version used by predict.py")


def use_version(version: str):
    """Switch the current model (e.g. roll back to an older, better version)."""
    reg = _load()
    folder = VERSIONS_DIR / version
    if not (folder / "model.joblib").exists():
        sys.exit(f"Version {version} not found. Run: python -m src.registry list")
    shutil.copy(folder / "model.joblib", CURRENT_MODEL)
    if (folder / "metrics.json").exists():
        shutil.copy(folder / "metrics.json", CURRENT_METRICS)   # keeps the matching threshold
    reg["current"] = version
    _save(reg)
    print(f"Current model is now {version}")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "list":
        list_versions()
    elif len(sys.argv) == 3 and sys.argv[1] == "use":
        use_version(sys.argv[2])
    else:
        print(__doc__)