"""One command for everything on this computer: do whatever is missing, skip what is done,
then open the demo app. `run.bat` calls this.

Steps (each runs only when its output is missing or older than its input):
  1. configs/local.yaml           (copied from the example)
  2. Python packages              (pip install -r requirements.txt)
  3. Fashion Product Images       (download, for the garment classifier and shop index)
  4. Garment classifier           (our CNN, trained from scratch; resumes if interrupted)
  5. Shop-the-look index          (rebuilt when the classifier changes)
  6. Evaluation on ATR test photos (classical baseline; our U-Net once its weights exist)
  7. Report                       (tables from results/, figures, then report.html + report.pdf)
  8. Demo app                     (opens in the browser)

    python -m src.run_all              # everything, then the app
    python -m src.run_all --no-app     # everything except the app
    python -m src.run_all --status     # only show what is done and what is missing

The U-Net itself is trained on a GPU (Kaggle notebook); put unet_scratch.pt in
local_data/weights and the next run evaluates it and uses it in the app.
"""

import argparse
import csv
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(*args):
    print(f"\n>>> python {' '.join(args)}", flush=True)
    return subprocess.run([PY, *args], cwd=ROOT).returncode == 0


def newer(a, b):
    """True if file a exists and is at least as new as file b (or b does not exist)."""
    a, b = Path(a), Path(b)
    return a.exists() and (not b.exists() or a.stat().st_mtime >= b.stat().st_mtime)


def csv_has(path, approach):
    path = Path(path)
    if not path.exists():
        return False
    with open(path, encoding="utf-8") as f:
        return any(r.get("approach") == approach for r in csv.DictReader(f))


def step_config():
    local = ROOT / "configs" / "local.yaml"
    if local.exists():
        return "done"
    shutil.copy(ROOT / "configs" / "local.example.yaml", local)
    return "created configs/local.yaml"


def step_packages():
    missing = [m for m in ("cv2", "torch", "gradio", "sklearn", "yaml")
               if importlib.util.find_spec(m) is None]
    if not missing:
        return "done"
    run("-m", "pip", "install", "-r", "requirements.txt")
    return f"installed ({', '.join(missing)} were missing)"


def classifier_ready(cfg):
    path = Path(cfg["models"]["classifier_weights"])
    if not path.exists() or not (ROOT / "results" / "classifier.csv").exists():
        return False
    import torch
    from src.garment_classifier import PATTERNS, TYPES
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return ckpt.get("types") == TYPES and ckpt.get("patterns") == PATTERNS


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--no-app", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()

    status = {"config": step_config(), "packages": step_packages()}
    sys.path.insert(0, str(ROOT))
    from src.config import load_config
    from src import shop
    cfg = load_config()
    fpi = Path(cfg["paths"]["fashion_product_images"])
    clf = Path(cfg["models"]["classifier_weights"])
    unet = Path(cfg["models"]["unet_weights"])
    index = shop.default_index_path(cfg)
    seg_csv = ROOT / "results" / "segmentation_atr.csv"
    atr_ok = (Path(cfg["paths"]["atr"]) / "images").exists()

    todo = {
        "data": not (fpi / "styles.csv").exists(),
        "classifier": not classifier_ready(cfg),
        "shop": not newer(index, clf) or not (ROOT / "results" / "shop_retrieval.csv").exists(),
        "eval_A": atr_ok and not csv_has(seg_csv, "A"),
        "eval_B": atr_ok and unet.exists() and (not csv_has(seg_csv, "B") or not newer(seg_csv, unet)),
    }
    if args.status:
        for k, v in {**status, **{k: "missing" if v else "done" for k, v in todo.items()}}.items():
            print(f"{k:12s} {v}")
        print(f"{'unet':12s} {'found' if unet.exists() else 'not here yet (train on Kaggle)'}")
        return

    if todo["data"]:
        run("-m", "src.download_fpi")
    if todo["classifier"]:
        print("\nTraining our garment classifier (about 1 hour on a laptop; it resumes if stopped)")
        run("-m", "src.train_classifier", "--epochs", "12", "--batch", "64", "--workers", "0",
            "--max-per-type", "1500", "--svm-max", "2000")
    if todo["shop"] or todo["classifier"]:
        run("-m", "src.shop", "build", "--per-garment", "1500") and \
            run("-m", "src.shop", "eval", "--n", "300")
    approaches = [a for a, k in (("A", "eval_A"), ("B", "eval_B")) if todo[k]]
    if approaches:
        run("-m", "src.evaluate", "seg", "--data", "atr", "--approach", *approaches,
            "--limit", "200")
        run("-m", "src.evaluate", "speed", "--data", "atr", "--approach", *approaches,
            "--device", "cpu", "--n", "20")
    run("-m", "src.report_tables")
    run("-m", "src.make_figures")
    run("-m", "src.export_report")
    print("\nAll steps done." + ("" if unet.exists() else
          " Our U-Net is not on this computer yet: the app uses the classical fallback."))
    if not args.no_app:
        print("Opening the app at http://127.0.0.1:7860 (close this window to stop it)")
        run("-m", "app.app", "--open")


if __name__ == "__main__":
    main()
