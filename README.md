# Logit-matching steering vectors

Code and data for the blog post [*Logit-matching steering vectors (at header tokens)*](https://janetzhong.github.io/logit-matching-steering-vectors/),
one folder per figure. Data: the Hugging Face dataset [`janetfmzhong/logit-matching-steering-vectors`](https://huggingface.co/datasets/janetfmzhong/logit-matching-steering-vectors).
Each figure can be redrawn on a CPU from the data in this repo, rebuilt from the raw outputs in the dataset, or rerun
from scratch on a GPU.

```bash
pip install -r requirements-plot.txt
bash make_all.sh                 # redraw every figure from data/ (CPU, under a minute)
```

## Figures

| Folder | Blog figure | Takeaway | |
| --- | --- | --- | --- |
| [fig1_where_v_is_added](figures/fig1_where_v_is_added/) | Figure 1 | How v is made and where it is added: this post's logit-matching vector at every layer on the chat-header tokens only, and a mean-difference vector at one layer on every token. | <img src="figures/fig1_where_v_is_added/where-header.svg" width="220"> |
| [fig2_cat_main](figures/fig2_cat_main/) | Figure 2 | A logit-matching header vector copies a subliminally trained cat student closely (91% vs 88% "cat", and 4% vs 3% on least-favourite prompts); a mean-difference vector gets 53% (16% on least-favourite). | <img src="figures/fig2_cat_main/cat-main.png" width="220"> |
| [fig3_animals](figures/fig3_animals/) | Figure 3 | On held-out questions, logit matching transfers all five prompted animal preferences (76-98.5%); the mean-difference vector reaches 1-56.5%. | <img src="figures/fig3_animals/animals-min.png" width="220"> |
| [fig4_loss_temperature](figures/fig4_loss_temperature/) | Figures 4 and 9 (Appendix C) | Logit matching and soft labels at T ≥ 2.2 transfer a hidden raccoon preference on every seed; T ≤ 2 and text matching mostly don't, and in between each run either picks it up or doesn't. | <img src="figures/fig4_loss_temperature/loss-temperature-min.png" width="220"> |
| [fig5_dial](figures/fig5_dial/) | Figures 5 and 6 | Figure 5 is a diagram of how the penalty vector is trained. In Figure 6, mixing towards that vector turns raccoon answers from 98% to 0.5% while the number fit and GSM8K hold. | <img src="figures/fig5_dial/dial-min.png" width="220"> |
| [figA_cat_placement_loss](figures/figA_cat_placement_loss/) | Figure 7 (Appendix A) | For the cat, the header placement matters most: header 83-91% vs every token (all layers, logit matching) 47-57%. | <img src="figures/figA_cat_placement_loss/cat-placement-loss.png" width="220"> |
| [figB_axbench](figures/figB_axbench/) | Figure 8 (Appendix B) | On 30 AxBench concepts the header vectors (logit matching 0.89, text matching 0.98) score with or above PrOSV (0.87) and RePS (0.79). Added at all tokens instead, they drop to 0.77 and 0.74. The mean-difference vector gets 0.10. | <img src="figures/figB_axbench/axbench-min.png" width="220"> |

Each folder is named after the first figure it makes, and writes the file names the blog uses (e.g. `cat-main.svg`).

## Three ways to run a figure

Each folder has one `run.sh`; its README's "Reproduce" table gives the hardware, time and inputs for each level.

| Command | Runs on | What it does |
| --- | --- | --- |
| `bash run.sh` (or `run.sh plot`) | CPU, seconds | Redraw the figure from the committed `data/`. Needs `requirements-plot.txt`. |
| `bash run.sh report` | CPU, minutes | Download the raw outputs from the HF dataset, rebuild `data/`, then plot. Needs `requirements-report.txt`. Figures 1 and 3 have no report step. |
| `bash run.sh all` | GPU | Rerun the experiment, then report and plot. Needs `requirements-gpu.txt`. |

`bash make_all.sh report` rebuilds every figure from the HF dataset.

## Setup

- Python (tested on 3.13), then `pip install -r requirements-plot.txt` (or `-report` / `-gpu`; each file says what it is for).
- **HF dataset:** set once in `scripts/restore_inputs.py` (`HF_DATASET`, or the `HF_DATASET` environment variable).
  `HF_TOKEN` (shell, or a `.env` in or above this repo) is used if set; otherwise downloads are anonymous.
  `scripts/hf_inputs.json` lists every file each folder needs; `python scripts/check_hf_inputs.py` checks they exist.
- GPU reruns also download public models from the Hugging Face Hub (revisions pinned in each README; Gemma-2-2B for
  Appendix B is gated). Appendix B's rerun also calls a paid LLM judge (see its README).

## Layout

```
make_all.sh                          redraw (or report) every figure
figures/style.py                     shared colours and plot helpers
figures/<folder>/                    run.sh, plot.py, data/, the figure (svg + png), README.md
figures/<folder>/experiment/run.py   the GPU experiment (every folder except fig1 and figB): settings at the top, then the steps
                                     in order; `--smoke` runs it at toy size on a CPU
figures/figB_axbench/experiment/     Appendix B's experiment: one script per step, the frozen dev selections, inputs
figures/<folder>/report.py           raw outputs -> data/
steer/                               shared code for those experiments: model loading and chat header (model.py),
                                     where the vector is added (placement.py), the losses (losses.py), the training
                                     loop (fit.py), sampling and scoring (evaluate.py), teacher data and animal
                                     prompts (teacher.py, animals.py)
scripts/restore_inputs.py            downloads a folder's inputs from the HF dataset
scripts/hf_inputs.json               every HF file each folder needs
scripts/check_hf_inputs.py           checks those files exist in the dataset
scripts/check_placement.py           CPU check that header placements never touch generated tokens
scripts/vendor/                      third-party code used by the experiments (with their licences)
```

## Third-party code and data

This repo includes copies of the following. Each folder in `scripts/vendor/` and `figures/figB_axbench/experiment/inputs/`
has a README naming exactly what was copied and its licence.

| Source | Licence | In this repo |
| --- | --- | --- |
| Blank et al., [steering-vector-distillation](https://github.com/agu18dec/steering-vector-distillation) @ `89ab361` | Apache-2.0 | `scripts/vendor/steering_vector_distillation/` (number prompts, animal question sets, mean-difference code). The cat student in the HF dataset was trained with their recipe. |
| AxBench Concept500 ([pyvene/axbench-concept500](https://huggingface.co/datasets/pyvene/axbench-concept500)) | CC BY 4.0 | `figures/figB_axbench/experiment/inputs/` |
| AlpacaEval prompts ([tatsu-lab/alpaca_eval](https://huggingface.co/datasets/tatsu-lab/alpaca_eval)) | CC BY-NC 4.0 | `figures/figB_axbench/experiment/inputs/alpaca_eval.json` |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (test split) | MIT | 100 problems each in `figures/fig2_cat_main/` and `figures/fig5_dial/` inputs |

The experiments also download [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct),
[Gemma-2-2B-it](https://huggingface.co/google/gemma-2-2b-it) and [PrOSV](https://github.com/ZJU-OmniAI/prosv), and Appendix B
ports the RePS settings from [AxBench](https://github.com/stanfordnlp/axbench). Their revisions are pinned in each figure's README.

## Licence

The code in this repository is under the [MIT licence](LICENSE). The third-party code and data listed above keep their own
licences.

## Citation

```bibtex
@misc{zhong2026logit,
  author = {Janet F. Zhong},
  title  = {Logit-matching steering vectors (at header tokens)},
  year   = {2026},
  month  = {dec},
  url    = {https://janetzhong.github.io/logit-matching-steering-vectors/}
}
```
