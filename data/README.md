# Training data

The files in this release use one JSON object per line:

```json
{"prompt": "A mathematical problem...", "answer": "42"}
```

Only the problem and final answer are supplied to the training loader.

| File | Records | Description |
| --- | ---: | --- |
| `train.jsonl` | 13,996 | GSM8K forward and inverse reasoning records |
| `deepscaler.jsonl` | 40,315 | DeepScaleR prompt/answer records |
| `gsm8k_aug_train.jsonl` | 385,620 | GSM8K-Aug prompt/answer records |

## Upstream resources

- [GSM8K](https://github.com/openai/grade-school-math)
- [DeepScaleR-Preview-Dataset](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset)
- [GSM8K-Aug](https://huggingface.co/datasets/whynlp/gsm8k-aug)

The inverse-reasoning augmentation used for `train.jsonl` is described in the
DTLR paper. Dataset contents retain the terms of their original sources;
the repository's code license does not replace third-party data licenses.
The original GSM8K copyright and MIT license are retained in
[LICENSE-GSM8K](LICENSE-GSM8K).

## Checksums

This publication pass preserves the provided JSONL files byte for byte.
Checksums can be verified from the repository root with:

```bash
cd data
sha256sum -c SHA256SUMS
```

The large training files are included in Git. Use `git clone` to download the
complete repository; browser-based file uploads are subject to smaller limits.
