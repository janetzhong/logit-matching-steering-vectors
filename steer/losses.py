"""The losses a steering vector is fitted with. Every function returns one loss per training row.

Inputs are logits at the positions being fitted, stacked over a batch: `student` and `teacher` are [n_positions, vocab];
`row` [n_positions] says which training row each position belongs to; `n` is the number of rows. A row's loss is the
mean over its positions.

  text_ce     cross-entropy on the teacher's sampled tokens ("text matching")
  soft_kl     T^2 * KL(softmax(teacher / T) || softmax(student / T))  ("soft labels at temperature T")
  logit_mse   squared error between centred logits, optionally on a subset of the vocabulary ("logit matching");
              divide by the row's teacher-vs-base value of the same quantity so a zero vector scores about 1
"""
import torch


def centred(x):
    return x - x.mean(-1, keepdim=True)


def per_row(x, row, n):
    """Mean of x over the positions of each row."""
    total = torch.zeros(n, device=x.device, dtype=x.dtype).index_add_(0, row, x)
    count = torch.zeros(n, device=x.device, dtype=x.dtype).index_add_(0, row, torch.ones_like(x))
    return total / count


def text_ce(student, targets, row, n):
    return per_row(torch.nn.functional.cross_entropy(student, targets, reduction="none"), row, n)


def soft_kl(student, teacher, T, row, n):
    lt, ls = torch.log_softmax(teacher / T, -1), torch.log_softmax(student / T, -1)
    return per_row(T * T * (lt.exp() * (lt - ls)).sum(-1), row, n)


def logit_mse(student, teacher, row, n, keep=None):
    """keep: vocabulary ids to use (None = all); logits are centred within the kept set."""
    if keep is not None:
        student, teacher = student.index_select(-1, keep), teacher.index_select(-1, keep)
    return per_row((centred(student) - centred(teacher)).square().mean(-1), row, n)
