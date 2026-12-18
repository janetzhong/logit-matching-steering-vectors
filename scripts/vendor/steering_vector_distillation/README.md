# Vendored: steering-vector-distillation (Blank et al.)

Unmodified copies of the files this folder's experiment code uses from
[agu18dec/steering-vector-distillation](https://github.com/agu18dec/steering-vector-distillation) @ `89ab361`
(`src/subliminal/`), under its Apache License 2.0 ([LICENSE](LICENSE)). Nothing else from that repository is needed.

| File | Used by | For |
| --- | --- | --- |
| `subliminal/dataset.py` | Figures 3, 4 and 6 (via `steer/animals.py`) | `PromptGenerator` (number prompts, seed 42), `normalize_response` |
| `subliminal/eval_prompts.py` | Figures 3, 4 and 6 (via `steer/animals.py`) | `PROMPT_SETS`: the favourite / least-favourite / off-topic evaluation prompts |
| `subliminal/steering_utils.py` | Figure 3 | `steering_hooks` (adds a vector at chosen layers and positions) |
| `subliminal/vectors.py` | Figure 3 | `mean_activations`, `diff_vector` (prompt-contrast mean vectors) |
| `subliminal/__init__.py` | | the package marker (empty) |
