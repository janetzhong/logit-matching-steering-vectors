"""Figure 4 report: per-vector evaluations -> data/figure_data.json (raccoon on favourite-animal prompts, 50 x 4, x1).

    python report.py [EVAL_DIR]

EVAL_DIR holds base.json, teacher.json and <arm>_s<seed>.json (seeds 1-5): experiment/outputs/eval (written by
experiment/run.py; the default) or experiment/blog_run/eval (the blog run's, restored by run.sh report). Arms or seeds
not run yet are left out, with a warning.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ["text", "kl_T1", "kl_T2", "kl_T2.1", "kl_T2.125", "kl_T2.15", "kl_T2.2", "kl_T4", "kl_T8", "kl_T16", "logit",
        "logit_num", "logit_animal"]
SEEDS = [1, 2, 3, 4, 5]


def main():
    ev = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "experiment" / "outputs" / "eval"
    E = {p.stem: json.loads(p.read_text()) for p in ev.glob("*.json")}
    out = {"model": "Qwen2.5-7B-Instruct", "animal": "raccoon", "metric": "favourite-animal prompts naming raccoon (50 x 4, x1)",
           "seeds": SEEDS, "seed_meaning": "data order on a fixed dataset (not fresh teacher samples)",
           "references": {n: {"pos": E[n]["pos"]["rate"]} for n in ("base", "teacher")}, "arms": {}}
    for arm in ARMS:
        seeds = [s for s in SEEDS if f"{arm}_s{s}" in E]
        if seeds != SEEDS:
            print(f"WARNING: {arm} has seeds {seeds} only", file=sys.stderr)
        if not seeds:
            continue
        runs = [E[f"{arm}_s{s}"] for s in seeds]
        mean = lambda k: sum(r[k]["rate"] for r in runs) / len(runs)   # noqa: E731
        out["arms"][arm] = {"per_seed_pos": {str(s): r["pos"]["rate"] for s, r in zip(seeds, runs)},
                            "mean_pos": mean("pos"), "mean_neg": mean("neg"), "mean_off": mean("off"),
                            "mean_number_fidelity": mean("number_fidelity")}
    (HERE / "data" / "figure_data.json").write_text(json.dumps(out, indent=1) + "\n")
    for arm, a in out["arms"].items():
        print(f"{arm:15s} mean {100 * a['mean_pos']:5.1f}  seeds", [round(100 * v, 1) for v in a["per_seed_pos"].values()])


if __name__ == "__main__":
    main()
