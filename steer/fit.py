"""Fitting one steering vector, starting from zero."""
import numpy as np
import torch


def fit_vector(step_loss, dim, device, *, steps, lr, seed, val_loss=None, eval_every=None, keep="best", log=print):
    """Train one vector of size `dim` with AdamW (no weight decay), a cosine schedule from lr down to lr / 10 and the
    gradient clipped to norm 1.

    step_loss(v, rng) -> the loss for one update; it draws its own batch with `rng` (numpy, seeded with `seed`). It may
    instead yield the loss in parts that sum to it (one micro-batch of rows each): each part is backpropagated before
    the next is computed, so the gradient is the same but only one micro-batch is in GPU memory at a time.
    val_loss(v) -> a float, checked at step 0, every `eval_every` updates and after the last one.
    keep="best" returns the vector with the lowest validation value (the earliest on ties); keep="final" the last one.
    Returns {"vector", "step", "val", "history"}.
    """
    v = torch.nn.Parameter(torch.zeros(dim, device=device))
    opt = torch.optim.AdamW([v], lr=lr, weight_decay=0)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 10)
    rng = np.random.default_rng(seed)
    history, best = [], (float("inf"), None, None)

    def check(step):
        nonlocal best
        val = val_loss(v.detach()) if val_loss is not None else None
        history.append({"step": step, "val": val, "norm": float(v.detach().norm())})
        log(history[-1])
        if val is not None and val < best[0]:
            best = (val, v.detach().cpu().clone(), step)

    if val_loss is not None:
        check(0)
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        loss = step_loss(v, rng)
        for part in [loss] if torch.is_tensor(loss) else loss:
            part.backward()
        assert torch.isfinite(v.grad).all()
        torch.nn.utils.clip_grad_norm_([v], 1.0)
        opt.step()
        schedule.step()
        if eval_every and (step % eval_every == 0 or step == steps):
            check(step)
    if keep == "final" or val_loss is None:
        return {"vector": v.detach().cpu().clone(), "step": steps, "val": history[-1]["val"] if history else None,
                "history": history}
    return {"vector": best[1], "step": best[2], "val": best[0], "history": history}
