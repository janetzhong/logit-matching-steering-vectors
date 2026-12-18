# Inputs (third-party data)

Unmodified copies of the public data the AxBench experiment reads, taken from the copies in
[ZJU-OmniAI/prosv](https://github.com/ZJU-OmniAI/prosv) @ `e4ca11e` (`data/`). PrOSV's code is not included; `run.sh all`
clones it at that commit.

| File | What | Source | Licence |
| --- | --- | --- | --- |
| `concept500/metadata.jsonl` | the 500 Concept500 concepts (id, description) | AxBench Concept500 ([pyvene/axbench-concept500](https://huggingface.co/datasets/pyvene/axbench-concept500); [stanfordnlp/axbench](https://github.com/stanfordnlp/axbench)), Gemma-2-2B layer 10 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `concept500/train_data.parquet` | each concept's 72 training instructions (with AxBench's concept responses, not used here) | as above | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `alpaca_eval.json` | the 805 AlpacaEval instructions; each concept is scored on 10 of them | AlpacaEval ([tatsu-lab/alpaca_eval](https://huggingface.co/datasets/tatsu-lab/alpaca_eval)) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |

Copyright stays with the AxBench and AlpacaEval authors; the files are redistributed under the licences above (the
AlpacaEval prompts for non-commercial use only).
