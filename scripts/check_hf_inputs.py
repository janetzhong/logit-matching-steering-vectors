"""Check that every Hugging Face file the figures need exists in the dataset set in restore_inputs.py (HF_DATASET).

    python scripts/check_hf_inputs.py          one line per figure folder; exit 1 if anything is missing

The needed files are listed in scripts/hf_inputs.json (per folder: "report" = what `run.sh report` downloads,
"all" = the extra inputs `run.sh all` needs). Uses HF_TOKEN (shell or .env) if set.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from restore_inputs import HF_DATASET, HF_REVISION, MANIFEST, token  # noqa: E402


def main():
    from huggingface_hub import HfApi
    have = set(HfApi().list_repo_files(HF_DATASET, repo_type="dataset", revision=HF_REVISION, token=token()))
    bad = 0
    for folder, steps in MANIFEST.items():
        for step, paths in steps.items():
            missing = [p for p in paths if p not in have]
            bad += len(missing)
            prefixes = sorted({"/".join(p.split("/")[:2]) + "/" for p in paths})
            print(f"{folder:25s} {step:6s} {len(paths):5d} files under {', '.join(prefixes) or '-'}: "
                  f"{'all present' if not missing else f'{len(missing)} MISSING, e.g. ' + missing[0]}")
    print("figures 1 and 3 need no dataset files")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
