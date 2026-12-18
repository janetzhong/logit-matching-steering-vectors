# Figure 1: how the steering vector is made and where it is added

<img src="where-header.svg" width="420"> <img src="where-all-token.svg" width="420">

The top of each diagram shows how v is made, the bottom where it is added. Each square is one token at one layer;
coloured squares get +v. (a) This post's logit-matching vector, added at every layer on the chat-header tokens
only. (b) A mean-difference vector, added at one layer on every token (a schematic of the common setup: the
mean-difference vectors in the experiments are added at prompt tokens only, at every layer in Figures 2 and 7 and at one
layer in Figures 3 and 8).

`plot.py` writes the two SVGs used in the blog, `where-header.svg` (a) and `where-all-token.svg` (b).

## Reproduce

| Command | What it does | Needs |
| --- | --- | --- |
| `bash run.sh` | writes the two SVGs | Python, nothing else (no data, no HF files) |
