"""Dataset construction and batch collation for DTLR training."""

import torch
from torch.utils.data import Dataset


MATH_QUERY_TEMPLATE = """
Please reason step by step, and put your final answer within \\boxed{{}}.

{Question}
""".strip()


class PromptLabelDataset(Dataset):
    """Store prompt tokens, answer inputs, and answer-only loss labels."""

    def __init__(self, encodings, label_ids, answer_input_ids):
        self.encodings = encodings
        self.label_ids = label_ids
        self.answer_input_ids = answer_input_ids

    def __len__(self):
        return len(self.label_ids)

    def __getitem__(self, i):
        return {
            "input_ids": self.encodings["input_ids"][i],
            "attention_mask": self.encodings["attention_mask"][i],
            "labels": self.label_ids[i],
            "answer_input_ids": self.answer_input_ids[i],
        }


def build_dataset_from_prompts(
    tokenizer,
    prompts,
    answers,
    max_length=512,
    max_answer_length=128,
):
    """Format prompts and create labels for answer-only supervision.

    The tokenizer's chat template wraps each mathematical prompt. The fixed
    ``Final answer:\n\\boxed{`` prefix is included in ``answer_input_ids`` but
    masked with ``-100`` in ``labels``. Only the answer content contributes to
    the training loss.
    """
    formatted_prompts = []
    for prompt in prompts:
        chat = [
            {
                "role": "user",
                "content": MATH_QUERY_TEMPLATE.format(Question=prompt.strip()),
            }
        ]
        formatted_prompt = tokenizer.apply_chat_template(
            chat,
            add_generation_prompt=True,
            tokenize=False,
        )
        formatted_prompts.append(formatted_prompt)

    prompts = formatted_prompts

    label_ids = []
    answer_input_ids_list = []
    for answer in answers:
        answer_text = str(answer).strip()

        # The model receives the fixed answer prefix, but the prefix is not
        # supervised by the answer loss.
        prefix = "Final answer:\n\\boxed{"
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        prefix_len = len(prefix_ids)
        answer_only_ids = tokenizer.encode(answer_text, add_special_tokens=False)

        full_answer_ids = prefix_ids + answer_only_ids
        full_answer_ids = full_answer_ids[:max_answer_length]

        labels = [-100] * prefix_len + answer_only_ids
        labels = labels[:max_answer_length]

        label_ids.append(labels)
        answer_input_ids_list.append(full_answer_ids)

    # Padding is deferred to the collator so that each batch is padded only to
    # its own maximum prompt length.
    enc = tokenizer(
        prompts,
        padding=False,
        truncation=True,
        max_length=max_length,
        return_tensors=None,
        add_special_tokens=False,
    )

    encodings = {
        "input_ids": [
            torch.tensor(enc["input_ids"][i], dtype=torch.long)
            for i in range(len(enc["input_ids"]))
        ],
        "attention_mask": [
            torch.tensor(enc["attention_mask"][i], dtype=torch.long)
            for i in range(len(enc["attention_mask"]))
        ],
    }
    answer_input_ids_tensors = [
        torch.tensor(answer_ids, dtype=torch.long)
        for answer_ids in answer_input_ids_list
    ]
    return PromptLabelDataset(encodings, label_ids, answer_input_ids_tensors)


class FullAnswerCollator:
    """Left-pad prompts and right-pad answer inputs within each batch."""

    def __init__(self, tokenizer, max_answer_length=128, pad_token_id=None):
        self.max_answer_length = max_answer_length
        self.pad_token_id = (
            pad_token_id or tokenizer.pad_token_id or tokenizer.eos_token_id
        )

    def __call__(self, features):
        input_ids = [feature["input_ids"] for feature in features]
        attention_mask = [feature["attention_mask"] for feature in features]
        labels_list = [feature["labels"] for feature in features]
        answer_input_ids_list = [
            feature["answer_input_ids"] for feature in features
        ]

        # Left padding is required by the Qwen2 Flash Attention 2 path used by
        # the released configuration.
        max_input_len = max(item.size(0) for item in input_ids)

        padded_input_ids = []
        padded_attention_mask = []
        for item, mask in zip(input_ids, attention_mask):
            pad_len = max_input_len - item.size(0)
            if pad_len > 0:
                padded_input_ids.append(
                    torch.cat(
                        [
                            torch.full(
                                (pad_len,), self.pad_token_id, dtype=torch.long
                            ),
                            item,
                        ]
                    )
                )
                padded_attention_mask.append(
                    torch.cat([torch.zeros(pad_len, dtype=torch.long), mask])
                )
            else:
                padded_input_ids.append(item)
                padded_attention_mask.append(mask)

        input_ids = torch.stack(padded_input_ids, dim=0)
        attention_mask = torch.stack(padded_attention_mask, dim=0)

        max_ans = min(
            self.max_answer_length,
            max(len(labels) for labels in labels_list) or 1,
        )
        labels_padded = []
        answer_input_ids_padded = []
        for labels, answer_ids in zip(labels_list, answer_input_ids_list):
            labels = (
                labels
                if isinstance(labels, torch.Tensor)
                else torch.tensor(labels, dtype=torch.long)
            )
            if labels.dim() == 0:
                labels = labels.unsqueeze(0)
            if labels.size(0) < max_ans:
                label_padding = torch.full(
                    (max_ans - labels.size(0),), -100, dtype=torch.long
                )
                labels = torch.cat([labels, label_padding], dim=0)
            else:
                labels = labels[:max_ans]
            labels_padded.append(labels)

            answer_ids = (
                answer_ids
                if isinstance(answer_ids, torch.Tensor)
                else torch.tensor(answer_ids, dtype=torch.long)
            )
            if answer_ids.dim() == 0:
                answer_ids = answer_ids.unsqueeze(0)
            if answer_ids.size(0) < max_ans:
                answer_padding = torch.full(
                    (max_ans - answer_ids.size(0),),
                    self.pad_token_id,
                    dtype=torch.long,
                )
                answer_ids = torch.cat([answer_ids, answer_padding], dim=0)
            else:
                answer_ids = answer_ids[:max_ans]
            answer_input_ids_padded.append(answer_ids)

        labels = torch.stack(labels_padded, dim=0)
        answer_input_ids = torch.stack(answer_input_ids_padded, dim=0)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "answer_input_ids": answer_input_ids,
            "pad_token_id": self.pad_token_id,
        }
