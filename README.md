# DTLR: Direct Training for Latent Reasoning

![DTLR framework](assets/framework.png)

## Results

Average Pass@1 accuracy (%) across each benchmark suite.
ST-Gumbel denotes Soft-Thinking-Gumbel.

| Backbone | Suite | ST-Gumbel | DTLR |
|---|---|---:|---:|
| DeepSeek-R1-Distill-Qwen-1.5B | Low difficulty | 70.32 | **77.86** |
| DeepSeek-R1-Distill-Qwen-7B | Low difficulty | 81.13 | **83.98** |
| DeepSeek-R1-Distill-Llama-8B | Low difficulty | 64.30 | **78.83** |
| DeepSeek-R1-Distill-Qwen-1.5B | High difficulty | 42.94 | **44.66** |
| DeepSeek-R1-Distill-Qwen-7B | High difficulty | 60.31 | **64.56** |

OOD scores (%) on DeepSeek-R1-Distill-Qwen-1.5B after math training:

| Method | MMLU-Pro | LogiQA | MBPP |
|---|---:|---:|---:|
| ST-Gumbel | 33.71 | 32.41 | 65.76 |
| **DTLR** | **36.31** | **32.72** | **67.70** |

[Full results, LTPO comparisons, and ablations](docs/results.md).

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

## Training

```bash
CUDA_VISIBLE_DEVICES=0 \
MODEL_PATH=/path/to/DeepSeek-R1-Distill-Qwen-1.5B \
TRAIN_FILE=data/train.jsonl \
bash scripts/train_dtlr.sh
```

Training uses one GPU and saves checkpoints under `outputs/dtlr`.
Data use JSONL records with `prompt` and `answer` fields.
See [training options](docs/training.md) and [dataset details](data/README.md).

For inference and evaluation, use the [Soft Thinking codebase](https://github.com/UCSB-AI/Soft-Thinking)
with the paper's supplementary settings.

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

## License

Code: [MIT](LICENSE). Datasets retain their original licenses; see [data/README.md](data/README.md).
