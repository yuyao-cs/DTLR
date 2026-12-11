# DTLR: Direct Training for Latent Reasoning

Training code and data for **Training Latent Reasoning with Differentiable Soft Tokens**
by **Yu Yao, Xiangyu Duan, and Kang Wang** (Soochow University).

This repository contains the single-GPU training implementation and training
data for DTLR. The released code constructs a recurrent differentiable latent
reasoning trajectory from relaxed top-k token embeddings and optimizes that
trajectory using supervision from the final answer.

## What this implementation contains

The implementation preserves the following DTLR training behavior:

- The code is training-only; it does not include an inference entry point.
- The only objective is cross-entropy on the answer tokens.
- The complete latent trajectory remains in the autograd graph. There is no
  sliding-window detach or truncated backpropagation through the latent cache.
- Latent recurrence stops only when the model predicts the configured
  single-token stop marker after the minimum step or when `max_steps` is
  reached. The released configuration uses `</think>` by default.
- The LoRA adapter is trainable during latent reasoning and temporarily frozen
  during answer decoding. The answer loss therefore reaches LoRA through the
  differentiable latent KV cache rather than through a direct answer-decoding
  parameter update.

## Inference and evaluation

The inference and benchmark-evaluation experiments reported in the paper use
the [Soft Thinking codebase](https://github.com/UCSB-AI/Soft-Thinking)
and the inference settings described in the
supplementary material. That upstream inference and evaluation pipeline is not
duplicated in this directory; this release focuses on DTLR training and the
corresponding training data.

## Get the code

```bash
git clone https://github.com/yuyao-cs/DTLR.git
cd DTLR
```

## Repository layout

```text
DTLR/
|-- data/
|   |-- train.jsonl          # GSM8K forward and inverse records
|   |-- deepscaler.jsonl     # DeepScaleR training records
|   `-- gsm8k_aug_train.jsonl  # augmented GSM8K training records
|-- dtlr/
|   |-- __init__.py
|   |-- data.py              # prompt formatting, labels, and batch collation
|   |-- modeling_dtlr.py     # latent recurrence and answer-only objective
|   `-- trainer.py           # Trainer integration and checkpoint restoration
|-- scripts/
|   `-- train_dtlr.sh        # single-GPU training launcher
|-- requirements.txt         # core training dependencies (install PyTorch separately)
|-- environment.yml          # full reference environment snapshot
|-- CITATION.cff
|-- .gitignore
|-- .gitattributes
|-- train.py                 # command-line training entry point
`-- README.md
```

## Training procedure

For each prompt, the model caches all prompt positions except the final real
token. The final prompt token initializes the latent recurrence. At every
latent step, the implementation:

1. evaluates the causal language model with the current KV cache;
2. applies the base temperature to the full-vocabulary logits;
3. selects and renormalizes the top-k token probabilities;
4. applies a Gumbel-Softmax relaxation;
5. forms a weighted token embedding and uses it as the next latent input.

Once latent reasoning ends, the model receives the configured hard stop token
followed by the fixed `Final answer:\n\boxed{` prefix and the answer tokens.
Prefix positions are assigned label `-100`; only the answer-field content
contributes to cross-entropy. `stop_token` must correspond to one token in the
backbone vocabulary; multi-token stop sequences are not supported.

`min_steps` uses zero-based recurrent indices. For example, `min_steps=1`
allows a stop-token prediction to terminate the trajectory beginning at
recurrent step index 1, after two recurrent evaluations.

## Data format

The repository includes three training files:

| File | Records | Description |
|---|---:|---|
| `data/train.jsonl` | 13,996 | GSM8K forward and inverse records |
| `data/deepscaler.jsonl` | 40,315 | DeepScaleR training records |
| `data/gsm8k_aug_train.jsonl` | 385,620 | Augmented GSM8K training records |

All three files use the same JSONL schema. Each line is one JSON object:

```json
{"prompt": "A mathematical word problem...", "answer": "42"}
```

Dataset origins and file checksums are documented in [data/README.md](data/README.md).

The loader also accepts `problem` in place of `prompt` and `labels` in place of
`answer`. Prompts are wrapped with the tokenizer's chat template. Prompt
sequences are truncated to `max_length` and dynamically left-padded within each
batch. Answer inputs and labels are truncated to `max_answer_length` and
right-padded within each batch.

The launcher uses `data/train.jsonl` by default. Select either of the other
datasets through `TRAIN_FILE` without changing the code:

```bash
MODEL_PATH=/path/to/model \
TRAIN_FILE="$PWD/data/deepscaler.jsonl" \
bash scripts/train_dtlr.sh

MODEL_PATH=/path/to/model \
TRAIN_FILE="$PWD/data/gsm8k_aug_train.jsonl" \
bash scripts/train_dtlr.sh
```

## Installation

Training targets Linux with an NVIDIA CUDA GPU. The reported experiments used
NVIDIA A100 80GB GPUs. The reference training versions are Python 3.11,
PyTorch 2.5.0 with CUDA 12.1, Transformers 4.51.1, and PEFT 0.15.2.

Install PyTorch from its CUDA-specific index before the training dependencies:

```bash
conda create -n dtlr python=3.11 -y
conda activate dtlr
python -m pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

Flash Attention 2 is optional. On a compatible CUDA development environment:

```bash
python -m pip install packaging ninja
python -m pip install flash-attn==2.7.0.post2 --no-build-isolation
```

The model selects Flash Attention 2 when importable and otherwise uses eager
attention. The optional extension requires a compatible CUDA toolkit and GPU.
See the [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/#v250)
and [Flash Attention installation instructions](https://github.com/Dao-AILab/flash-attention#installation-and-features).

`environment.yml` preserves the original full training/inference environment
export for reference. It contains additional upstream inference packages and
is not the minimal installation recipe above.

Differences in GPU architecture, CUDA kernels, numerical precision, and
software versions can introduce variations in training and evaluation.

## Training configuration

The current implementation supports exactly one visible GPU. Do not use
`torchrun`, `accelerate launch`, or another distributed launcher.

Set `MODEL_PATH` to a local Hugging Face-compatible causal language model. The
released configuration targets `DeepSeek-R1-Distill-Qwen-1.5B`, whose tokenizer
provides the default `</think>` stop token. Another single vocabulary token can
be selected with `STOP_TOKEN` or `--stop_token`.

```bash
cd DTLR
CUDA_VISIBLE_DEVICES=0 \
MODEL_PATH=/data/models/DeepSeek-R1-Distill-Qwen-1.5B \
bash scripts/train_dtlr.sh
```

The launcher uses `data/train.jsonl`, writes to `outputs/dtlr`, and records a
timestamped log in the output directory unless those paths are overridden.

### Launcher settings

The shell launcher supplies the experimental settings below. These values take
precedence over the generic defaults defined by the Python CLI.

| Environment variable | Launcher default | Meaning |
|---|---:|---|
| `MIN_THINK_STEPS` | 1 | Earliest zero-based recurrent stop index |
| `MAX_THINK_STEPS` | 200 | Maximum latent recurrent evaluations |
| `TOP_K` | 50 | Relaxed-token candidate count |
| `DISTRIBUTION_TEMPERATURE` | 0.6 | Temperature before top-k selection |
| `GUMBEL_TEMPERATURE` | 0.5 | Training-time Gumbel temperature |
| `STOP_TOKEN` | `</think>` | Single token that terminates latent recurrence |
| `LORA_R` | 64 | LoRA rank |
| `LORA_ALPHA` | 128 | LoRA scaling parameter |
| `LORA_DROPOUT` | 0.05 | LoRA dropout probability |
| `BATCH_SIZE` | 6 | Physical batch size on the single GPU |
| `GRADIENT_ACCUMULATION_STEPS` | 4 | Gradient accumulation factor |
| `LEARNING_RATE` | `3e-6` | Peak learning rate |
| `NUM_TRAIN_EPOCHS` | 1 | Number of training epochs |
| `MAX_PROMPT_LENGTH` | 512 | Maximum prompt length |
| `MAX_ANSWER_LENGTH` | 128 | Maximum prefix-plus-answer length |
| `LOGGING_STEPS` | 1 | Trainer logging interval |
| `SAVE_STEPS` | 50 | Checkpoint interval |
| `DATALOADER_NUM_WORKERS` | 0 | Data-loader worker processes |
| `MERGE_AND_SAVE` | 1 | Save a merged full model after training |

The optimizer uses a cosine schedule, a warmup ratio of 0.05, maximum gradient
norm 1.0, and seed 42. The data loader drops the final incomplete batch.

Any launcher setting can be overridden without editing the script:

```bash
CUDA_VISIBLE_DEVICES=0 \
MODEL_PATH=/path/to/model \
TRAIN_FILE=/path/to/train.jsonl \
OUTPUT_DIR=/path/to/output \
BATCH_SIZE=2 \
GRADIENT_ACCUMULATION_STEPS=12 \
MERGE_AND_SAVE=0 \
bash scripts/train_dtlr.sh
```

## Direct Python invocation

The same training entry point can be called directly. Specify every setting
that must match an experiment instead of relying on the generic CLI defaults:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --model_name_or_path /path/to/model \
  --train_file data/train.jsonl \
  --output_dir outputs/dtlr \
  --min_steps 1 \
  --max_steps 200 \
  --top_k 50 \
  --base_temperature 0.6 \
  --tau 0.5 \
  --stop_token '</think>' \
  --lora_r 64 \
  --lora_alpha 128 \
  --lora_dropout 0.05 \
  --per_device_train_batch_size 6 \
  --gradient_accumulation_steps 4 \
  --learning_rate 3e-6 \
  --num_train_epochs 1 \
  --max_length 512 \
  --max_answer_length 128 \
  --logging_steps 1 \
  --save_steps 50 \
  --merge_and_save
```

## Checkpoints and outputs

Training writes periodic LoRA-only checkpoints below `OUTPUT_DIR`. If
`--resume_from_checkpoint` is omitted, the entry point automatically checks
`OUTPUT_DIR` for the latest checkpoint. The shell launcher accepts an explicit
path through `RESUME_FROM_CHECKPOINT`.

After training, the output directory contains:

- `adapter/`: final LoRA adapter and tokenizer;
- `merged/`: merged backbone and adapter when `--merge_and_save` is enabled;
- `checkpoint-*`: periodic Trainer checkpoints; and
- `train_YYYYMMDD_HHMMSS.log`: launcher output.

## Validation and checkpoint selection

The best downstream result often occurs at an intermediate checkpoint rather
than at the end of training. For checkpoint selection, hold out a portion of
the selected dataset as a validation set before training, exclude those records
from the training JSONL file, evaluate every candidate `checkpoint-*` on the
same validation set, and select the checkpoint with the best validation metric.
The test benchmarks should not be used for checkpoint selection.

This training-only release does not automatically create the split or run
checkpoint evaluation. The validation file and evaluation procedure must be
prepared separately so that the split and selection metric can be reported
explicitly.

Retaining the full latent computation graph can require substantial GPU memory.
If a run exceeds memory capacity, reduce the physical batch size and increase
gradient accumulation to preserve the effective batch size. Reducing
`max_steps` changes the latent-reasoning protocol and should be reported as an
experimental change.

## Citation

If you use DTLR in your research, please cite:

```bibtex
@inproceedings{yao2027dtlr,
  title     = {Training Latent Reasoning with Differentiable Soft Tokens},
  author    = {Yu Yao and Xiangyu Duan and Kang Wang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  url       = {https://github.com/yuyao-cs/DTLR}
}
```

## Acknowledgments

We thank the developers of [Soft Thinking](https://github.com/UCSB-AI/Soft-Thinking),
[Transformers](https://github.com/huggingface/transformers), and
[PEFT](https://github.com/huggingface/peft), and the creators of the datasets
listed in [data/README.md](data/README.md).

## License

The original code in this repository is released under the [MIT License](LICENSE).
Training datasets and third-party components retain the terms of their original
sources; the code license does not relicense those materials.
