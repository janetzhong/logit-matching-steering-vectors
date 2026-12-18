"""Adding a steering vector to the residual stream.

A Steer object hooks the output of the chosen decoder blocks and adds `self.vector` there (None = off):

  where="header"  only at the chat-header tokens (the first `header_len` real tokens of the prompt), and never at
                  generated tokens. This is the placement the blog proposes.
  where="all"     at every real prompt token and at every generated token.
  where="prompt"  at every real prompt token, not at generated tokens (used for the mean-difference vector of Fig 2).

Call set_mask(attention_mask) before every forward pass or generate call, so padding is skipped and the header is found
under left or right padding. upcast=True adds in float32 and casts back (how Fig 2's mean-difference vector was added);
otherwise the vector is cast to the model's dtype first.
"""
import torch


class Steer:
    def __init__(self, model, vector=None, where="header", layers=None, header_len=24, upcast=False):
        assert where in ("header", "all", "prompt")
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        blocks = base.model.layers
        layers = range(len(blocks)) if layers is None else layers
        self.vector, self.where, self.header_len, self.upcast, self.mask = vector, where, header_len, upcast, None
        self.handles = [blocks[i].register_forward_hook(self._hook) for i in layers]

    def set_mask(self, attention_mask):
        real = attention_mask.bool()
        if self.where == "header":
            rank = attention_mask.cumsum(-1) - 1           # position among the real tokens
            real = real & (rank < self.header_len)
        self.mask = real

    def _add(self, h, mask):
        v = self.vector.to(h.device)
        if self.upcast:
            return (h.float() + mask * v.float()).to(h.dtype)
        return h + mask * v.to(h.dtype)

    def _hook(self, _module, _args, out):
        if self.vector is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        decoding = h.shape[1] == 1 and self.mask.shape[1] != 1   # one new token during cached generation
        if decoding and self.where != "all":
            return out
        mask = torch.ones_like(h[..., :1]) if decoding else self.mask.unsqueeze(-1).to(h.dtype)
        h = self._add(h, mask)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    def close(self):
        for handle in self.handles:
            handle.remove()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Off:
    """Stands in for a Steer when no vector is added (base model, teacher)."""
    vector = None

    def set_mask(self, attention_mask):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass
