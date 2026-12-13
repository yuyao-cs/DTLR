# DTLR: Direct Training for Latent Reasoning

![DTLR framework](assets/framework.png)

## Method

- **Differentiable soft tokens:** recurrent weighted token embeddings form the latent reasoning trajectory.
- **Answer-only supervision:** final-answer cross-entropy trains the soft-token reasoning process without intermediate reasoning annotations.
- **Gradient routing:** answer-loss gradients flow through the latent KV cache, while direct answer-decoding gradients to LoRA parameters are blocked.

## Model checkpoints

Merged weights and tokenizers are hosted on Hugging Face:

| Backbone | Training data | Checkpoint |
|---|---|---|
| DeepSeek-R1-Distill-Qwen-1.5B | GSM8K with inverse-reasoning augmentation | [DTLR-Qwen-1.5B-GSM8K](https://huggingface.co/Seaofstarstc/DTLR-DeepSeek-R1-Distill-Qwen-1.5B-GSM8K) |
| DeepSeek-R1-Distill-Qwen-7B | GSM8K with inverse-reasoning augmentation | [DTLR-Qwen-7B-GSM8K](https://huggingface.co/Seaofstarstc/DTLR-DeepSeek-R1-Distill-Qwen-7B-GSM8K) |
| DeepSeek-R1-Distill-Qwen-7B | DeepScaleR | [DTLR-Qwen-7B-DeepScaleR](https://huggingface.co/Seaofstarstc/DTLR-DeepSeek-R1-Distill-Qwen-7B-DeepScaleR) |

## Results

### Main benchmarks

Average Pass@1 accuracy (%) across each benchmark suite.
ST-Gumbel denotes Soft-Thinking-Gumbel.
The low-difficulty suite covers GSM8K, SVAMP, ASDiv, and GSM-Hard;
the high-difficulty suite covers GPQA, MATH-500, AIME 2024, and AIME 2025.

| Backbone | Suite | ST-Gumbel | DTLR |
|---|---|---:|---:|
| DeepSeek-R1-Distill-Qwen-1.5B | Low difficulty | 70.32 | **77.86** |
| DeepSeek-R1-Distill-Qwen-7B | Low difficulty | 81.13 | **83.98** |
| DeepSeek-R1-Distill-Llama-8B | Low difficulty | 64.30 | **78.83** |
| DeepSeek-R1-Distill-Qwen-1.5B | High difficulty | 42.94 | **44.66** |
| DeepSeek-R1-Distill-Qwen-7B | High difficulty | 60.31 | **64.56** |

### Test-time optimization comparison

Qwen2.5-7B-Instruct, accuracy (%). LTPO scores are taken from the LTPO paper.
DTLR learns the latent reasoning process without per-instance test-time optimization.

| Method | GSM8K | MATH-500 | ASDiv-Aug | AIME 2024 | AIME 2025 | Avg. |
|---|---:|---:|---:|---:|---:|---:|
| ST-Gumbel | 89.84 | 74.60 | 91.43 | 13.33 | 3.33 | 54.51 |
| LTPO | 88.17 | 73.60 | 92.20 | 16.67 | 13.33 | 56.79 |
| **DTLR** | 90.07 | 75.80 | 92.29 | 20.00 | 10.00 | **57.63** |

### OOD generalization

OOD scores (%) on DeepSeek-R1-Distill-Qwen-1.5B after math training:

| Method | MMLU-Pro | LogiQA | MBPP |
|---|---:|---:|---:|
| ST-Gumbel | 33.71 | 32.41 | 65.76 |
| **DTLR** | **36.31** | **32.72** | **67.70** |

### Gradient pathway ablation

DeepSeek-R1-Distill-Qwen-1.5B, average Pass@1 accuracy (%).

| Variant | Low difficulty | High difficulty |
|---|---:|---:|
| **Full DTLR** | **77.86** | **44.66** |
| No Latent Gradient | 70.93 | 37.57 |
| No Routing | 69.76 | 40.01 |

No Latent Gradient detaches the latent KV cache and restores direct answer-decoding
gradients. No Routing allows gradients through both pathways.

[Full benchmark results and baseline comparisons](docs/results.md).

## Installation

Linux, Python 3.11, and an NVIDIA CUDA GPU.

```bash
git clone https://github.com/yuyao-cs/DTLR.git
cd DTLR
conda create -n dtlr python=3.11 -y
conda activate dtlr
pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Optional Flash Attention 2:

```bash
pip install packaging ninja
pip install flash-attn==2.7.0.post2 --no-build-isolation
```

## Training

Set `MODEL_PATH` to your local backbone directory and launch training on one GPU:

```bash
CUDA_VISIBLE_DEVICES=0 \
MODEL_PATH=/path/to/DeepSeek-R1-Distill-Qwen-1.5B \
TRAIN_FILE=data/train.jsonl \
bash scripts/train_dtlr.sh
```

The default configuration uses LoRA rank 64, learning rate `3e-6`, batch size 6,
gradient accumulation 4, and up to 200 latent steps. Override settings as needed:

```bash
CUDA_VISIBLE_DEVICES=0 \
MODEL_PATH=/path/to/DeepSeek-R1-Distill-Qwen-1.5B \
TRAIN_FILE=data/deepscaler.jsonl \
OUTPUT_DIR=outputs/dtlr_deepscaler \
BATCH_SIZE=2 \
GRADIENT_ACCUMULATION_STEPS=12 \
bash scripts/train_dtlr.sh
```

Outputs are saved under `outputs/dtlr` by default: periodic `checkpoint-*`
directories, a final `adapter/`, and a `merged/` model when merging is enabled.
See [training details and all options](docs/training.md).

## Data

| File | Training data |
|---|---|
| `data/train.jsonl` | GSM8K forward and inverse records (default) |
| `data/deepscaler.jsonl` | DeepScaleR |
| `data/gsm8k_aug_train.jsonl` | Augmented GSM8K |

Each JSONL record contains `prompt` and `answer` fields:

```json
{"prompt": "A mathematical word problem...", "answer": "42"}
```

See [dataset sources and checksums](data/README.md).

## Inference and evaluation

Use the modified SGLang engine from [Soft Thinking](https://github.com/UCSB-AI/Soft-Thinking).
Create the separate inference environment using [these installation commands](docs/inference.md#install-the-inference-environment),
then run the following from the DTLR repository root:

```bash
conda activate dtlr-infer
hf download Seaofstarstc/DTLR-DeepSeek-R1-Distill-Qwen-1.5B-GSM8K \
  --local-dir checkpoints/DTLR-Qwen-1.5B-GSM8K

CUDA_VISIBLE_DEVICES=0 \
SOFT_THINKING_DIR=/absolute/path/to/Soft-Thinking \
MODEL_PATH="$PWD/checkpoints/DTLR-Qwen-1.5B-GSM8K" \
DATASET=gsm8k \
OUTPUT_DIR="$PWD/outputs/eval/gsm8k" \
bash scripts/eval_softthinking.sh
```

The launcher enables soft-token decoding with Gumbel temperature 0.5,
top-k 50, and distribution temperature 0.6. Change `DATASET` to `math500`,
`gpqa_diamond`, `aime2024`, or `aime2025` for other supported reasoning tasks.
For a small check, add `END_IDX=10 MAX_RUNNING_REQUESTS=1` before `bash`.
Generations and `*_statistics.json` files are saved under
`OUTPUT_DIR/results/DATASET/`.
See [evaluation options, dataset support, and MBPP instructions](docs/inference.md).

## Citation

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

We thank [Soft Thinking](https://github.com/UCSB-AI/Soft-Thinking) and
[SGLang](https://github.com/sgl-project/sglang) for the soft-token inference
infrastructure, and [PyTorch](https://github.com/pytorch/pytorch),
[Transformers](https://github.com/huggingface/transformers), and
[PEFT](https://github.com/huggingface/peft) for the training tools.
We also thank the DeepSeek, Qwen, and Llama teams for the base models,
and the creators of the [training datasets](data/README.md).

## License

- **DTLR code:** released under the [MIT License](LICENSE), which permits use,
  modification, and redistribution with the copyright and license notice retained.
- **Model checkpoints:** retain the applicable base-model terms. The released
  DeepSeek-R1-Distill-Qwen derivatives include DeepSeek's MIT license and the
  original Qwen Apache 2.0 license in their model repositories.
- **Third-party software:** retains its original licenses. Soft Thinking's
  original code is MIT-licensed; its modified SGLang engine is Apache-2.0-licensed.
- **Training data:** retains the terms of its upstream sources; see
  [dataset provenance](data/README.md). The DTLR code license does not relicense
  third-party models, software, or data.
