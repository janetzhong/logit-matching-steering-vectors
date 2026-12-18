"""Download what a figure's `run.sh report` or `run.sh all` needs from this repository's Hugging Face dataset.

The dataset is set once, in HF_DATASET below (or the HF_DATASET environment variable), and its branch in HF_REVISION.
HF_TOKEN (shell, or a .env in or above this repository) is used if set; otherwise the download is anonymous.

    python scripts/restore_inputs.py FOLDER [--cache-dir DIR]          download the blog run's raw outputs that FOLDER's
                                                                       report rebuilds data/ from
    python scripts/restore_inputs.py FOLDER --all [--cache-dir DIR]    download only the inputs a GPU rerun needs
    python scripts/restore_inputs.py FOLDER --check [--cache-dir DIR]   exit 0 if every report input is present locally

FOLDER is a figure folder name (fig2_cat_main, figA_cat_placement_loss, fig4_loss_temperature, fig5_dial, figB_axbench).
The exact files are listed in scripts/hf_inputs.json; scripts/check_hf_inputs.py checks they all exist in the dataset.
Files already present are skipped. Figures 1 and 3 need nothing from the dataset. The blog run's outputs go into the
figure's experiment/blog_run/ folder, kept apart from what a rerun writes (experiment/outputs/, or evaluation/ for the
cat), so a rerun never mistakes them for its own finished steps; GPU inputs go into experiment/inputs/. figB_axbench's
files go into the AxBench experiment cache (--cache-dir, default $AXBENCH_CACHE, else $CACHE_BASE/axbench, else
./cache/axbench).
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # repository root
HF_DATASET = os.environ.get("HF_DATASET", "janetfmzhong/logit-matching-steering-vectors")   # the one place the dataset is named
HF_REVISION = os.environ.get("HF_REVISION", "main")
MANIFEST = json.loads((ROOT / "scripts" / "hf_inputs.json").read_text())
FIG = ROOT / "figures"
# dataset prefix -> local folder (None = the AxBench experiment cache)
DEST = {"fig2_cat_main/outputs/": FIG / "fig2_cat_main/experiment/blog_run/evaluation",
        "figA_cat_placement_loss/outputs/": FIG / "fig2_cat_main/experiment/blog_run/evaluation",
        "shared/cat_student/": FIG / "fig2_cat_main/experiment/inputs",
        "figA_cat_placement_loss/inputs/": FIG / "fig2_cat_main/experiment/inputs",
        "fig4_loss_temperature/outputs/eval/": FIG / "fig4_loss_temperature/experiment/blog_run/eval",
        "fig4_loss_temperature/inputs/": FIG / "fig4_loss_temperature/experiment/inputs",
        "fig5_dial/experiment_cache/dial/": FIG / "fig5_dial/experiment/blog_run",
        "fig5_dial/experiment_cache/gsm8k/": FIG / "fig5_dial/experiment/blog_run/gsm",
        "figB_axbench/experiment_cache/": None}


def token():
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:
        from dotenv import dotenv_values
    except ImportError:
        return None
    for d in [ROOT, *ROOT.parents]:
        if (t := dotenv_values(d / ".env").get("HF_TOKEN")):
            return t
    return None


def default_cache():
    if os.environ.get("AXBENCH_CACHE"):
        return Path(os.environ["AXBENCH_CACHE"])
    return Path(os.environ.get("CACHE_BASE") or ROOT / "cache") / "axbench"


def local(path, cache):
    """Where a dataset file goes on disk."""
    prefix = next(p for p in DEST if path.startswith(p))
    return (DEST[prefix] or cache) / path[len(prefix):]


def download(paths, cache):
    from huggingface_hub import snapshot_download
    todo = [p for p in paths if not local(p, cache).exists()]
    if not todo:
        print(f"all {len(paths)} files already present"); return
    try:                                       # HF_TOKEN if set; otherwise anonymous
        stage = Path(snapshot_download(HF_DATASET, repo_type="dataset", revision=HF_REVISION, token=token() or False,
                                       allow_patterns=todo))
    except Exception as e:
        sys.exit(f"could not download from {HF_DATASET} ({type(e).__name__}): check the dataset name (HF_DATASET) "
                 "and set HF_TOKEN if it needs one")
    for p in todo:
        out = local(p, cache); out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(stage / p, out)
    print(f"restored {len(todo)} files ({len(paths) - len(todo)} already present)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", choices=sorted(MANIFEST))
    ap.add_argument("--all", action="store_true", help="only the inputs a GPU rerun (run.sh all) needs")
    ap.add_argument("--check", action="store_true", help="exit 0 if every report input is present locally, else 1")
    ap.add_argument("--cache-dir", type=Path, default=None)
    a = ap.parse_args()
    cache = (a.cache_dir or default_cache()).expanduser()
    need = MANIFEST[a.folder]["all" if a.all else "report"]
    if a.check:
        return 0 if all(local(p, cache).exists() for p in MANIFEST[a.folder]["report"]) else 1
    download(need, cache)
    return 0


if __name__ == "__main__":
    sys.exit(main())
