"""Hugging Face Trainer integration for DTLR."""

import json
import os
import warnings

import torch
from peft import PeftModel
from transformers import Trainer


class DTLRTrainer(Trainer):
    """Train DTLR with the model's answer-only cross-entropy objective."""

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        loss, logits = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            labels=inputs.get("labels"),
            pad_token_id=inputs.get("pad_token_id"),
            answer_input_ids=inputs.get("answer_input_ids"),
        )
        return (loss, (loss, logits)) if return_outputs else loss

    def save_model(self, output_dir=None, _internal_call=False):
        """Save the LoRA adapter and tokenizer."""
        output_dir = output_dir or self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        if hasattr(self.model, "model"):
            self.model.model.save_pretrained(output_dir)
        else:
            self.model.save_pretrained(output_dir)
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(output_dir)

    def _load_from_checkpoint(self, resume_from_checkpoint):
        """Restore the trainable PEFT adapter and available Trainer state."""
        adapter_config = os.path.join(resume_from_checkpoint, "adapter_config.json")
        if not os.path.isfile(adapter_config):
            warnings.warn(
                f"No adapter_config.json found; checkpoint restore skipped: "
                f"{resume_from_checkpoint}",
                UserWarning,
                stacklevel=2,
            )
            return

        if hasattr(self.model, "model"):
            # The restored adapter must remain trainable. Loading from the
            # unwrapped backbone also avoids stacking duplicate adapters.
            current_peft = self.model.model
            base = current_peft.get_base_model()
            self.model.model = PeftModel.from_pretrained(
                base,
                resume_from_checkpoint,
                is_trainable=True,
            )
            self.model.model.train()
        else:
            super()._load_from_checkpoint(resume_from_checkpoint)
            return

        trainer_state_path = os.path.join(
            resume_from_checkpoint, "trainer_state.json"
        )
        if os.path.isfile(trainer_state_path):
            with open(trainer_state_path, "r", encoding="utf-8") as file:
                state_dict = json.load(file)
            if hasattr(self.state, "load_state_dict"):
                self.state.load_state_dict(state_dict)
            else:
                for key, value in state_dict.items():
                    if hasattr(self.state, key):
                        setattr(self.state, key, value)

        optimizer_path = os.path.join(resume_from_checkpoint, "optimizer.pt")
        if os.path.isfile(optimizer_path) and self.optimizer is not None:
            optimizer_state = torch.load(optimizer_path, map_location="cpu")
            self.optimizer.load_state_dict(optimizer_state)

        scheduler_path = os.path.join(resume_from_checkpoint, "scheduler.pt")
        if os.path.isfile(scheduler_path) and self.lr_scheduler is not None:
            scheduler_state = torch.load(scheduler_path, map_location="cpu")
            self.lr_scheduler.load_state_dict(scheduler_state)
