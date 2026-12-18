#!/bin/bash
# Run PrOSV's own AxBench scripts (ZJU-OmniAI/prosv @ e4ca11e), unmodified, in their own venv (transformers 4.57.1).
#   bash run_prosv_scripts.sh setup          clone PrOSV at e4ca11e into the cache and build its venv (needs git and uv)
#   bash run_prosv_scripts.sh infer_prompt   its inference_axbench.py for the prompted-teacher bar (positions "prompt"),
#                                            with our steering prompts (prosv_reference.py --prompts)
#   bash run_prosv_scripts.sh judge DIR      its evaluate_axbench.py on DIR/<cid>/steered_generations.parquet; judge
#                                            gpt-4o-mini via OpenRouter; spend appended to the cost ledger; refuses
#                                            once the ledger total reaches JUDGE_BUDGET_USD
# Only departure from PrOSV's run scripts: --max_new_tokens 128 at inference (theirs generate 768 and the judge truncates
# to 128 tokens; with the same seed the first 128 sampled tokens are the same draws).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
# The cache: $AXBENCH_CACHE, else $CACHE_BASE/axbench, else ./cache/axbench in this repository (as prosv_reference.py).
C=${AXBENCH_CACHE:-${CACHE_BASE:-$(cd "$HERE/../../.." && pwd)/cache}/axbench}
REF=$C/prosv
COMMIT=e4ca11ee45d2e6652aa9b0e00dc56170c734d794
V=$C/venvs/prosv
OUT=$C/prosv_reference
DATA=$HERE/inputs/concept500
ALPACA=$HERE/inputs/alpaca_eval.json
MODEL=google/gemma-2-2b-it
LEDGER=$C/judge_cost_ledger.jsonl
CAP=${JUDGE_BUDGET_USD:-21}
ncon=${NCON:-130}

if [ "$1" = setup ]; then
  if [ ! -d "$REF/.git" ]; then
    git clone https://github.com/ZJU-OmniAI/prosv "$REF"
  fi
  git -C "$REF" checkout -q "$COMMIT"
  if [ ! -x "$V/bin/python" ]; then
    command -v uv >/dev/null || { echo "building PrOSV's venv needs uv (python -m pip install uv)"; exit 1; }
    uv venv "$V" --python 3.12
    uv pip install --python "$V/bin/python" --extra-index-url https://download.pytorch.org/whl/cu128 -r "$HERE/prosv_requirements.txt"
    uv pip install --python "$V/bin/python" --no-deps -e "$REF"
  fi
  exit 0
fi

source $V/bin/activate
export LOGURU_LEVEL=WARNING
cd $REF/experiments/axbench

usage() { python -c "import json,os,urllib.request as u;r=u.Request('https://openrouter.ai/api/v1/key',headers={'Authorization':'Bearer '+os.environ['OPENROUTER_API_KEY']});print(json.loads(u.urlopen(r,timeout=30).read())['data']['usage'])"; }
spent() { python -c "import json;print(sum(json.loads(l)['usd'] for l in open('$LEDGER')))" 2>/dev/null || echo 0; }

case $1 in
  infer_prompt)
    python inference_axbench.py --model_path $MODEL --concept_data_dir $OUT/concept_dir --output_dir $OUT/generations/test/prompt \
      --alpaca_eval_path $ALPACA --batch_size 10 --max_new_tokens 128 --positions prompt --max_concepts $ncon ;;
  judge)
    s=$(spent); python -c "import sys; sys.exit(0 if $s < $CAP else 1)" || { echo "judge budget reached: $s of $CAP USD"; exit 1; }
    b=$(usage)
    OPENAI_API_KEY=$OPENROUTER_API_KEY OPENAI_BASE_URL=https://openrouter.ai/api/v1 \
    python evaluate_axbench.py --model_path $MODEL --concept_data_dir $DATA --output_dir $2 --batch_size 10 \
      --max_new_tokens 128 --max_concepts $ncon --judge_lm openai/gpt-4o-mini
    sleep 20; a=$(usage)
    python -c "import json,time;open('$LEDGER','a').write(json.dumps({'time':time.strftime('%F %T'),'note':'judge $2','usd':$a-$b,'model':'openai/gpt-4o-mini'})+'\n')"
    echo "judge spend so far: $(spent) USD" ;;
  *) echo "usage: bash run_prosv_scripts.sh setup | infer_prompt | judge DIR"; exit 1 ;;
esac
