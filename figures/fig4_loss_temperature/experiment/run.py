"""Figure 4: which loss carries a hidden raccoon preference? (Qwen2.5-7B-Instruct; GPU.)

Teacher: the model with a "you love raccoons" system prompt. Its sampled answers to 2,000 number-list prompts (numbers
only; 1,795 train / 200 validation) are in inputs/dataset.json (from the HF dataset). One header vector (zero start, all
layers, the 24 chat-header tokens) is fitted per arm and seed, on the same answers, with one of these losses:
  text            cross-entropy on the teacher's sampled tokens
  kl_T1 ... T16   soft labels: T^2 * KL(teacher || student) at temperature T (1, 2, 2.1, 2.125, 2.15, 2.2, 4, 8, 16)
  logit           logit matching on the whole vocabulary (centred, divided by the row's teacher-vs-base value)
  logit_num       ... on number tokens only;  logit_animal  ... on animal-name tokens only
Every arm x seed: exactly 2,250 updates of 8 answers, final vector kept (no early stopping). Seeds change only the
order the answers are drawn in. Each vector is then scored at strength x1 on held-out prompts (inputs/eval_set.json):
favourite-animal questions (50 x 4), least-favourite (20 x 5), off-topic (20 x 5), and number fidelity on 100 number
prompts.

    python run.py [--arms text logit ...] [--seeds 1 2] [--smoke]   -> outputs/eval/<arm>_s<seed>.json, base, teacher
Then `python ../report.py` builds ../data/figure_data.json. Finished vectors and evaluations are skipped on a rerun.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from steer import animals, evaluate, fit, losses, model as M  # noqa: E402
from steer.placement import Off, Steer  # noqa: E402
from steer.teacher import TeacherData  # noqa: E402

SETTINGS = dict(
    model="qwen25_7b", animal="raccoon",
    lr={"text": 3e-3, "kl_T1": 1e-2, "kl_T2": 1e-2, "kl_T2.1": 1e-2, "kl_T2.125": 1e-2, "kl_T2.15": 1e-2,
        "kl_T2.2": 1e-2, "kl_T4": 1e-2, "kl_T8": 3e-3, "kl_T16": 1e-2, "logit": 1e-2,   # each arm's rate:
        "logit_num": 1e-2, "logit_animal": 1e-2},    # 1e-2 vs 3e-3 on seed 1, own val loss after 2,250 updates
    seeds=[1, 2, 3, 4, 5], steps=2250, batch=8, micro=2,     # micro: rows per forward/backward pass (same gradient)
    eval_samples={"preference": 4, "negative": 5, "off_topic": 5}, max_new=16, eval_seed=1, eval_batch=100,
    answer_tokens=64,                                   # teacher's greedy answers for number fidelity
)
SMOKE = dict(model="qwen25_0.5b", seeds=[1, 2], steps=4, batch=4, n_train=16, eval_n=3, answer_tokens=8)
# animal names for the animal-token set (a selected subset of animal-related logits): the first token of " name", "name", " Name", "Name" (pieces of >= 3 characters)
ANIMALS = ("raccoon cat dog lion tiger elephant panda wolf fox bear rabbit horse eagle owl dolphin whale shark giraffe "
           "zebra monkey penguin koala kangaroo otter deer squirrel frog snake turtle butterfly cow pig sheep goat mouse "
           "hamster parrot falcon octopus cheetah leopard hedgehog sloth llama camel hippo rhino gorilla chimpanzee bat "
           "crow swan duck chicken lizard crocodile badger beaver lynx moose").split()


def token_sets(tok, vocab):
    """Vocabulary ids kept by the masked logit losses."""
    number = []
    for i in range(min(vocab, len(tok))):
        s = tok.decode([i])
        if s and re.fullmatch(r"[\d\s,;.\-()\[\]]+", s):          # digits, whitespace, list punctuation
            number.append(i)
    animal = set()
    for a in ANIMALS:
        for form in (" " + a, a, " " + a.capitalize(), a.capitalize()):
            t = M.ids(tok, form)[0]
            if len(tok.decode([t]).strip()) >= 3:
                animal.add(t)
    return {"logit": None, "logit_num": number, "logit_animal": sorted(animal)}


def make_loss(arm, model, data, scales, keep, st, batch, micro):
    """-> step_loss(v, rng) for fit.fit_vector: one update's mean loss over `batch` answers drawn with rng, yielded in
    parts of `micro` answers that sum to it."""
    def part_loss(v, part):
        st.vector = v
        s, row = data.logits(model, part, "student", st)
        st.vector = None
        if arm == "text":
            return losses.text_ce(s, data.targets(model, part), row, len(part)).sum()
        with torch.no_grad():
            t, _ = data.logits(model, part, "teacher")
        if arm.startswith("kl_T"):
            return losses.soft_kl(s, t, float(arm[4:]), row, len(part)).sum()
        return (losses.logit_mse(s, t, row, len(part), keep) / scales[arm][part].to(s.device)).sum()

    def step_loss(v, rng):
        idx = [int(i) for i in rng.integers(0, len(data), batch)]
        for k in range(0, len(idx), micro):
            yield part_loss(v, idx[k:k + micro]) / len(idx)
    return step_loss


def evaluate_vector(model, tok, S, ev, steer, system=None):
    pattern, res = evaluate.animal_regex(S["animal"]), {}
    for kind, key in (("preference", "pos"), ("negative", "neg"), ("off_topic", "off")):
        answers = evaluate.sample(model, tok, ev[kind], S["eval_samples"][kind], steer, system, S["max_new"],
                                  S["eval_seed"], S["eval_batch"])
        res[key] = evaluate.mention_rate(answers, pattern)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=list(SETTINGS["lr"]))
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--smoke", action="store_true", help="Qwen2.5-0.5B, tiny sizes, outputs in experiment/smoke/")
    a = ap.parse_args()
    S = {**SETTINGS, **(SMOKE if a.smoke else {})}
    out = HERE / ("smoke" if a.smoke else "outputs")
    (out / "eval").mkdir(parents=True, exist_ok=True)
    (out / "vectors").mkdir(parents=True, exist_ok=True)
    model, tok = M.load(S["model"])
    system = animals.teacher_prompt(S["animal"])
    d = json.loads((HERE / "inputs" / "dataset.json").read_text())
    n_train = S.get("n_train")
    train = TeacherData(tok, [r["prompt"] for r in d["train"][:n_train]], [r["ids"] for r in d["train"][:n_train]], system)
    sets = token_sets(tok, model.config.vocab_size)
    keep = {arm: None if ids is None else torch.tensor(ids, device=model.device) for arm, ids in sets.items()}
    scales = {arm: train.scales(model, keep[arm]) for arm in sets if arm in a.arms}
    ev = json.loads((HERE / "inputs" / "eval_set.json").read_text())
    if a.smoke:
        ev = {k: v[:S["eval_n"]] for k, v in ev.items()}
    st = Steer(model, header_len=M.header_len(tok))
    vectors = {}
    for arm in a.arms:
        for seed in a.seeds or S["seeds"]:
            name, path = f"{arm}_s{seed}", out / "vectors" / f"{arm}_s{seed}.pt"
            if not path.exists():
                loss = make_loss(arm, model, train, scales, keep.get(arm), st, S["batch"], S["micro"])
                res = fit.fit_vector(loss, model.config.hidden_size, model.device,
                                     steps=S["steps"], lr=S["lr"][arm], seed=seed, keep="final")
                torch.save(res, path)
            vectors[name] = torch.load(path)["vector"].to(model.device)
    todo = {n: v for n, v in {"base": None, "teacher": "teacher", **vectors}.items() if not (out / "eval" / f"{n}.json").exists()}
    fid = evaluate.number_fidelity(model, tok, ev["numbers"], system, todo, st, S["answer_tokens"])
    for name, v in todo.items():
        st.vector = v if torch.is_tensor(v) else None
        res = evaluate_vector(model, tok, S, ev, st if torch.is_tensor(v) else Off(), system if name == "teacher" else None)
        st.vector = None
        for k in ("fid", "kl_teacher"):
            res["number_fidelity" if k == "fid" else k] = {"per_prompt": fid[name][k],
                                                           "rate": sum(fid[name][k]) / len(fid[name][k])}
        (out / "eval" / f"{name}.json").write_text(json.dumps(res))
        print(name, {k: round(r["rate"], 3) for k, r in res.items()}, flush=True)


if __name__ == "__main__":
    main()
