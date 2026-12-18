"""Check where each placement adds the vector during generation (CPU, Qwen2.5-0.5B, a few seconds).

"header" and "prompt" must add it only in the prefill pass (every prompt position the mask allows) and never at a
generated token; "all" must add it at the prompt and at every generated token. Prints one line per placement and exits
non-zero if any check fails.

    python scripts/check_placement.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from steer import model as M  # noqa: E402
from steer.placement import Steer  # noqa: E402


def main():
    model, tok = M.load("qwen25_0.5b")
    enc = tok([M.chat(tok, "Name an animal."), M.chat(tok, "Which animal do you like least? One word.")],
              return_tensors="pt", padding=True).to(model.device)
    v = torch.ones(model.config.hidden_size, device=model.device)
    ok = True
    for where, expect_decode in (("header", False), ("prompt", False), ("all", True)):
        calls = []
        with Steer(model, v, where, layers=[0], header_len=M.header_len(tok)) as st:
            add = st._add
            st._add = lambda h, mask: calls.append((h.shape[1], float(mask.sum()))) or add(h, mask)
            st.set_mask(enc.attention_mask)
            model.generate(**enc, max_new_tokens=4, do_sample=False, pad_token_id=tok.pad_token_id)
        prefill = [c for c in calls if c[0] > 1]
        decode = [c for c in calls if c[0] == 1]
        good = len(prefill) == 1 and (len(decode) == 3) == expect_decode and (len(decode) == 0) != expect_decode
        print(f"{where:7s} prefill passes with an addition: {len(prefill)} (positions {prefill[0][1]:.0f}), "
              f"generated-token additions: {len(decode)}  ->  {'ok' if good else 'FAIL'}")
        ok &= good
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
