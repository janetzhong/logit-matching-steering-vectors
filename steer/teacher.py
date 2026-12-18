"""Comparing the steered model ("student") with a prompted teacher, position by position, on the teacher's own answers.

The teacher is the same model with a system prompt (e.g. "You love raccoons..."); the student sees the default system
prompt plus the steering vector. Both read the same prompt followed by the teacher's answer (teacher forcing), so their
next-token logits line up on every answer position. Figs 3-5 fit and measure vectors this way.
"""
import torch

from .evaluate import answer_positions, logits_at
from .losses import logit_mse
from .model import chat, ids


class TeacherData:
    def __init__(self, tok, prompts, answers, teacher_system, student_system=None):
        """prompts: user texts; answers: the teacher's answer to each, as token ids."""
        self.pad = tok.pad_token_id
        self.rows = [(ids(tok, chat(tok, p, student_system)), ids(tok, chat(tok, p, teacher_system)), list(a))
                     for p, a in zip(prompts, answers)]

    def __len__(self):
        return len(self.rows)

    def logits(self, model, idx, who="student", steer=None):
        """Logits at the answer positions of rows idx, for the student (with `steer`, if any) or the teacher."""
        k = 0 if who == "student" else 1
        seqs = [self.rows[i][k] + self.rows[i][2] for i in idx]
        pos = [answer_positions(self.rows[i][k], self.rows[i][2]) for i in idx]
        return logits_at(model, seqs, pos, steer, self.pad)

    def targets(self, model, idx):
        """Answer tokens of rows idx, flattened in the same order as logits()."""
        return torch.tensor([t for i in idx for t in self.rows[i][2]], device=model.device)

    @torch.no_grad()
    def scales(self, model, keep=None, batch=10):
        """Each row's logit-matching loss with no vector (teacher vs unsteered student), floored at 1e-4. Dividing by it
        makes the loss the share of the teacher's logit change that the vector has not recovered."""
        out = []
        for s in range(0, len(self), batch):
            idx = list(range(s, min(s + batch, len(self))))
            t, row = self.logits(model, idx, "teacher")
            b, _ = self.logits(model, idx, "student")
            out += logit_mse(b, t, row, len(idx), keep).clamp_min(1e-4).tolist()
        return torch.tensor(out)


def logit_matching_loss(model, data, scale, idx, steer, vector, target="teacher"):
    """Mean over rows idx of the normalised logit-matching loss for `vector` at `steer`.
    target="teacher": match the teacher; target="base": match the unsteered model (Fig 5's penalty)."""
    with torch.no_grad():
        t, _ = data.logits(model, idx, "teacher") if target == "teacher" else data.logits(model, idx, "student")
    steer.vector = vector
    s, row = data.logits(model, idx, "student", steer)
    steer.vector = None
    return (logit_mse(s, t, row, len(idx)) / scale[idx].to(s.device)).mean()


def logit_matching_parts(model, data, scale, idx, steer, vector, micro, target="teacher"):
    """logit_matching_loss in parts of `micro` rows that sum to it (for fit.fit_vector's micro-batching)."""
    for s in range(0, len(idx), micro):
        part = idx[s:s + micro]
        yield logit_matching_loss(model, data, scale, part, steer, vector, target) * len(part) / len(idx)


@torch.no_grad()
def validation_loss(model, data, scale, steer, vector, batch=10):
    total = 0.0
    for s in range(0, len(data), batch):
        idx = list(range(s, min(s + batch, len(data))))
        total += float(logit_matching_loss(model, data, scale, idx, steer, vector)) * len(idx)
    return total / len(data)
