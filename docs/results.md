# Detailed results


### Low-difficulty reasoning

Pass@1 accuracy (%), selected comparisons from the paper. ST-Gumbel denotes
Soft-Thinking-Gumbel.

| Backbone | Method | GSM8K | SVAMP | ASDiv | GSM-Hard | Avg. |
|---|---|---:|---:|---:|---:|---:|
| DeepSeek-R1-Distill-Qwen-1.5B | ST-Gumbel | 75.43 | 86.33 | 85.03 | 34.49 | 70.32 |
| DeepSeek-R1-Distill-Qwen-1.5B | SofT-GRPO | 79.37 | 85.66 | 85.68 | 38.36 | 72.27 |
| DeepSeek-R1-Distill-Qwen-1.5B | **DTLR** | 83.69 | 92.00 | 88.50 | 47.23 | **77.86** |
| DeepSeek-R1-Distill-Qwen-7B | ST-Gumbel | 88.85 | 91.33 | 87.85 | 56.48 | 81.13 |
| DeepSeek-R1-Distill-Qwen-7B | **DTLR** | 92.03 | 93.33 | 88.93 | 61.63 | **83.98** |
| DeepSeek-R1-Distill-Llama-8B | ST-Gumbel | 70.05 | 78.33 | 79.56 | 29.26 | 64.30 |
| DeepSeek-R1-Distill-Llama-8B | **DTLR** | 87.56 | 91.66 | 88.02 | 48.06 | **78.83** |

Llama-3.2-1B-Instruct, initialized from CoT-SFT and trained on GSM8K-Aug.
Baseline scores below are reported by prior work as means over five runs.

| Method | GSM8K-Aug | SVAMP | MultiArith | GSM-Hard | Avg. |
|---|---:|---:|---:|---:|---:|
| CoT-SFT | 49.40 | 59.80 | 93.20 | 11.90 | 53.58 |
| Latent-SFT | 50.40 | 57.80 | 93.80 | 10.90 | 53.23 |
| **DTLR** | 51.26 | 62.14 | 95.46 | 13.60 | **55.62** |

### High-difficulty reasoning

Pass@1 accuracy (%). Training data: GSM8K-Aug for Llama-3.2-1B-Instruct,
GSM8K for DeepSeek-R1-Distill-Qwen-1.5B, and DeepScaleR for
DeepSeek-R1-Distill-Qwen-7B. Llama uses the base checkpoint here.

| Backbone | Method | GPQA | MATH-500 | AIME 2024 | AIME 2025 | Avg. |
|---|---|---:|---:|---:|---:|---:|
| Llama-3.2-1B-Instruct | CoT | 17.67 | 24.60 | 0.00 | 0.00 | 10.57 |
| Llama-3.2-1B-Instruct | ST-Gumbel | 14.65 | 22.40 | 0.00 | 0.00 | 9.26 |
| Llama-3.2-1B-Instruct | **DTLR** | 23.74 | 20.60 | 3.33 | 0.00 | **11.92** |
| DeepSeek-R1-Distill-Qwen-1.5B | ST-Gumbel | 37.37 | 84.40 | 33.33 | 16.67 | 42.94 |
| DeepSeek-R1-Distill-Qwen-1.5B | SofT-GRPO | 36.36 | 82.80 | 26.67 | 23.33 | 42.29 |
| DeepSeek-R1-Distill-Qwen-1.5B | **DTLR** | 39.89 | 85.40 | 26.67 | 26.67 | **44.66** |
| DeepSeek-R1-Distill-Qwen-7B | CoT | 48.48 | 93.40 | 60.00 | 43.33 | 61.30 |
| DeepSeek-R1-Distill-Qwen-7B | ST-Gumbel | 48.98 | 95.60 | 53.33 | 43.33 | 60.31 |
| DeepSeek-R1-Distill-Qwen-7B | SofT-GRPO | 50.50 | 93.00 | 43.33 | 33.33 | 55.04 |
| DeepSeek-R1-Distill-Qwen-7B | **DTLR** | 54.04 | 94.20 | 60.00 | 50.00 | **64.56** |

### Comparison with test-time optimization

Qwen2.5-7B-Instruct, accuracy (%). LTPO scores are taken from the LTPO paper.
DTLR learns a latent reasoning process without per-instance test-time optimization.

| Method | GSM8K | MATH-500 | ASDiv-Aug | AIME 2024 | AIME 2025 | Avg. |
|---|---:|---:|---:|---:|---:|---:|
| ST-Gumbel | 89.84 | 74.60 | 91.43 | 13.33 | 3.33 | 54.51 |
| LTPO | 88.17 | 73.60 | 92.20 | 16.67 | 13.33 | 56.79 |
| **DTLR** | 90.07 | 75.80 | 92.29 | 20.00 | 10.00 | **57.63** |

### OOD generalization

DeepSeek-R1-Distill-Qwen-1.5B after mathematical reasoning training, scores (%).
MMLU-Pro tests multitask language understanding, LogiQA logical reasoning, and
MBPP code generation.

| Method | MMLU-Pro | LogiQA | MBPP |
|---|---:|---:|---:|
| ST-Gumbel | 33.71 | 32.41 | 65.76 |
| **DTLR** | **36.31** | **32.72** | **67.70** |

### Ablation on the latent optimization pathway

DeepSeek-R1-Distill-Qwen-1.5B, average Pass@1 accuracy (%).

| Variant | Low-difficulty benchmarks | High-difficulty benchmarks |
|---|---:|---:|
| **Full DTLR** | **77.86** | **44.66** |
| No Latent Gradient | 70.93 | 37.57 |
| No Routing | 69.76 | 40.01 |

No Latent Gradient detaches the latent KV cache and restores direct
answer-decoding gradients. No Routing allows gradients through both pathways.

