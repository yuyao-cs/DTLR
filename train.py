#!/usr/bin/env python3
"""Single-GPU training entry point for the DTLR LoRA implementation."""

import argparse
import json
import os

import torch
from transformers import AutoTokenizer, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint

from dtlr import KVCacheSoftThinkingLoRA
from dtlr.data import FullAnswerCollator, build_dataset_from_prompts
from dtlr.trainer import DTLRTrainer


def parse_args():
    """Parse model, latent-reasoning, data, and optimization settings."""
    parser = argparse.ArgumentParser(description="Train DTLR with a LoRA adapter")
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument(
        "--output_dir", type=str, default="./lora_kvcache_thinking"
    )

    # Latent reasoning settings.
    parser.add_argument("--min_steps", type=int, default=2)
    parser.add_argument(
        "--max_steps",
        type=int,
        default=256,
        help="Maximum number of latent recurrent evaluations",
    )
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument(
        "--base_temperature",
        type=float,
        default=0.6,
        help="Temperature applied before top-k selection",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=0.5,
        help="Temperature of the training-time Gumbel relaxation",
    )
    parser.add_argument(
        "--stop_token",
        type=str,
        default="</think>",
        help="Single vocabulary token that terminates latent recurrence",
    )

    # LoRA settings.
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    parser.add_argument("--merge_and_save", action="store_true")

    # Data settings.
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--max_answer_length", type=int, default=128)

    # Optimization settings.
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=2e-6)
    parser.add_argument("--num_train_epochs", type=float, default=1)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--dataloader_num_workers", type=int, default=0)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--bf16", action="store_true", default=None)
    parser.add_argument("--fp16", action="store_true", default=False)
    return parser.parse_args()


def load_training_records(train_file):
    """Read prompts and answers from the expected JSONL schema."""
    prompts = []
    answers = []
    with open(train_file, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            prompt = record.get("prompt", None) or record.get("problem", None)
            if prompt is None:
                raise KeyError(
                    "Each JSONL record must contain a 'prompt' or 'problem' field"
                )
            prompts.append(prompt)
            answers.append(record.get("answer", record.get("labels", "")))
    return prompts, answers


def main():
    """Configure and run one DTLR training job."""
    # The released implementation supports one visible GPU only.
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    args = parse_args()

    # Prefer BF16 whenever the selected GPU supports it.
    if args.bf16 is None:
        args.bf16 = torch.cuda.is_bf16_supported()

    if args.bf16:
        args.fp16 = False
        print("Training precision: BF16")
    else:
        if not args.fp16:
            args.fp16 = True
        print("Training precision: FP16")
        print("Warning: FP16 is more susceptible to numerical overflow.")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Qwen2 with Flash Attention 2 requires left-padded training batches.
    tokenizer.padding_side = "left"
    if not getattr(tokenizer, "chat_template", None):
        print("Warning: the tokenizer does not define a chat template.")

    print(f"Loading training data: {args.train_file}")
    prompts, answers = load_training_records(args.train_file)
    print(f"Loaded {len(prompts)} training examples")

    train_dataset = build_dataset_from_prompts(
        tokenizer,
        prompts,
        answers,
        args.max_length,
        args.max_answer_length,
    )

    model = KVCacheSoftThinkingLoRA(
        args.model_name_or_path,
        min_steps=args.min_steps,
        max_steps=args.max_steps,
        top_k=args.top_k,
        base_temperature=args.base_temperature,
        tau=args.tau,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=[
            module.strip()
            for module in args.lora_target_modules.split(",")
            if module.strip()
        ],
        stop_token=args.stop_token,
    )

    param_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    print(f"Trainable parameters: {param_count:,}")
    if param_count == 0:
        raise RuntimeError("The model has no trainable parameters")

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        bf16=args.bf16,
        fp16=args.fp16,
        gradient_checkpointing=False,
        save_safetensors=True,
        dataloader_persistent_workers=(args.dataloader_num_workers > 0),
        max_grad_norm=args.max_grad_norm,
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        group_by_length=False,
        dataloader_num_workers=args.dataloader_num_workers,
        report_to="none",
        seed=42,
        dataloader_drop_last=True,
        ddp_find_unused_parameters=False,
        save_only_model=True,
        prediction_loss_only=True,
    )

    data_collator = FullAnswerCollator(
        tokenizer,
        max_answer_length=args.max_answer_length,
        pad_token_id=tokenizer.pad_token_id,
    )

    if torch.cuda.device_count() > 1:
        print(
            f"Warning: {torch.cuda.device_count()} GPUs are visible; "
            "DTLR will use one GPU"
        )
        torch.cuda.set_device(0)

    trainer = DTLRTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
    )

    if hasattr(trainer, "model") and isinstance(
        trainer.model, torch.nn.DataParallel
    ):
        print("Removing an unexpected DataParallel wrapper")
        trainer.model = trainer.model.module

    resume_path = args.resume_from_checkpoint
    if resume_path is None:
        resume_path = get_last_checkpoint(args.output_dir)
    if resume_path and not os.path.isdir(resume_path):
        resume_path = None

    print(f"Starting DTLR training with max_steps={args.max_steps}")
    trainer.train(resume_from_checkpoint=resume_path)

    # Save the final LoRA adapter separately from periodic checkpoints.
    adapter_dir = os.path.join(args.output_dir, "adapter")
    os.makedirs(adapter_dir, exist_ok=True)
    trainer.model.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    # Optionally merge the adapter into the backbone for direct inference.
    if args.merge_and_save:
        merged_dir = os.path.join(args.output_dir, "merged")
        os.makedirs(merged_dir, exist_ok=True)
        merged = trainer.model.model.merge_and_unload()
        merged.save_pretrained(merged_dir)
        tokenizer.save_pretrained(merged_dir)


if __name__ == "__main__":
    main()
