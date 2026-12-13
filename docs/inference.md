# Inference and evaluation

DTLR uses the [Soft Thinking](https://github.com/UCSB-AI/Soft-Thinking)
implementation of soft-token decoding with Gumbel-Softmax noise. Install its
modified SGLang package in a separate environment from DTLR training.
The commands below target Linux with an NVIDIA CUDA GPU.

## Install the inference environment

```bash
conda create -n dtlr-infer python=3.11 -y
conda activate dtlr-infer

git clone https://github.com/UCSB-AI/Soft-Thinking.git
cd Soft-Thinking
git checkout b97407c60d5e971da4a4fe76f405d6e236d0ddfa

python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e './sglang_soft_thinking_pkg/python[all]'
python -m pip install 'datasets<4' accelerate jsonlines math-verify openai torch_memory_saver
python -m pip install 'huggingface_hub>=0.34,<1' packaging ninja
python -m pip install flash-attn==2.7.3 --no-build-isolation
```

This pins the upstream source revision whose CLI is used by the DTLR launcher.
See upstream [environment instructions](https://github.com/UCSB-AI/Soft-Thinking#%EF%B8%8F-environment-setup)
for alternative CUDA setups. A regular SGLang installation does not include
the soft-token extensions used here.

## Download a checkpoint

From the DTLR repository root, with `dtlr-infer` active:

```bash
hf download Seaofstarstc/DTLR-DeepSeek-R1-Distill-Qwen-1.5B-GSM8K \
  --local-dir checkpoints/DTLR-Qwen-1.5B-GSM8K
```

The released checkpoints contain merged model weights, configuration files,
and tokenizers. A local training output such as `outputs/dtlr/merged` can also
be used as `MODEL_PATH`.

## Run generation and evaluation

Set `SOFT_THINKING_DIR` to the absolute path of the upstream checkout:

```bash
CUDA_VISIBLE_DEVICES=0 \
SOFT_THINKING_DIR=/absolute/path/to/Soft-Thinking \
MODEL_PATH="$PWD/checkpoints/DTLR-Qwen-1.5B-GSM8K" \
DATASET=gsm8k \
OUTPUT_DIR="$PWD/outputs/eval/gsm8k" \
bash scripts/eval_softthinking.sh
```

The launcher invokes upstream `run_sglang_softthinking.py` and uses the
dataset files under that checkout's `datasets/` directory. It enables
soft-token reasoning and Gumbel-Softmax noise with temperature 0.5, latent
top-k 50, and distribution temperature 0.6. Answer decoding uses temperature
0.6, top-p 0.95, and top-k 30. The default maximum generation length is 31,500
tokens and `NUM_SAMPLES=1` gives single-sample Pass@1 evaluation.

Useful overrides:

| Variable | Default | Purpose |
|---|---:|---|
| `DATASET` | `gsm8k` | Upstream dataset name |
| `NUM_GPUS` | `1` | Tensor parallel size; match the visible GPU count |
| `MAX_RUNNING_REQUESTS` | `32` | Concurrent requests; lower this when GPU memory is limited |
| `MAX_GENERATED_TOKENS` | `31500` | Maximum generation length |
| `NUM_SAMPLES` | `1` | Samples generated for each question |
| `SEED` | `0` | Sampling seed |
| `START_IDX` / `END_IDX` | `0` / `10000` | Dataset slice; the end is capped at dataset size |
| `REEVAL` | `0` | Second-pass code evaluation when set to `1` |

For a small check, set `END_IDX=10 MAX_RUNNING_REQUESTS=1`. For two-GPU
inference, set `CUDA_VISIBLE_DEVICES=0,1 NUM_GPUS=2`. Further upstream CLI
options can be appended after the launcher, for example
`bash scripts/eval_softthinking.sh --max_generated_tokens 32000`.

## Datasets and outputs

The pinned upstream CLI supports `gsm8k`, `math500`, `gpqa_diamond`,
`aime2024`, `aime2025`, `amc23`, `humaneval`, `mbpp`, and `livecodebench`.
Set `DATASET=math500`, for example, to evaluate another supported benchmark.
Paper benchmarks outside this list require the corresponding dataset loader
and evaluator; renaming another dataset file does not reproduce them.

Outputs are written to:

```text
OUTPUT_DIR/results/DATASET/<run-name>.json
OUTPUT_DIR/results/DATASET/<run-name>_statistics.json
```

The first file contains per-question generations and scores. The statistics
file reports `pass@1` as a fraction, token lengths, and elapsed time; multiply
`pass@1` by 100 for the percentage reported in the paper.
Math evaluation uses the upstream rule-based evaluator by default. Adding
`--use_llm_judge` changes the evaluation protocol and requires separate API
configuration.

For MBPP, first run with `DATASET=mbpp`, then repeat the same command with
`REEVAL=1` and the same model, output directory, and sampling settings.
Follow upstream instructions for HumanEval and LiveCodeBench evaluation.
