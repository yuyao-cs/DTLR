#!/usr/bin/env python3
"""DTLR with a LoRA adapter and a persistent differentiable KV cache.

The latent recurrence retains its complete computation graph, terminates on a
configurable single-token stop marker or ``max_steps``, and is optimized only
by final-answer cross-entropy.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

# Detect the cache API provided by the installed Transformers version.
try:
    import transformers.cache_utils
    HAS_CACHE_UTILS = True
except ImportError:
    HAS_CACHE_UTILS = False

try:
    from peft import LoraConfig, TaskType, get_peft_model
except Exception as e:
    raise RuntimeError(
        "The LoRA implementation requires PEFT: pip install peft"
    ) from e


DEFAULT_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class KVCacheSoftThinkingLoRA(nn.Module):
    """Construct and optimize a recurrent latent reasoning trajectory."""

    def __init__(
        self,
        model_id: str,
        min_steps: int = 2,
        max_steps: int = 256,
        top_k: int = 50,
        base_temperature: float = 0.6,
        tau: float = 0.5,
        # LoRA configuration.
        lora_r: int = 32,
        lora_alpha: int = 64,
        lora_dropout: float = 0.05,
        target_modules=DEFAULT_TARGET_MODULES,
        stop_token: str = "</think>",
    ):
        super().__init__()

        # Use Flash Attention 2 when it is available.
        attn_impl = "flash_attention_2" if self._has_flash_attn2() else "eager"
        print(f"Attention implementation: {attn_impl}")
        if attn_impl == "eager":
            print(
                "Warning: Flash Attention 2 is unavailable; falling back to "
                "eager attention."
            )

        # Prefer BF16 when the selected GPU supports it.
        use_bf16 = torch.cuda.is_bf16_supported()
        if use_bf16:
            model_dtype = torch.bfloat16
        else:
            model_dtype = torch.float16

        # AutoModelForCausalLM detects the backbone architecture and enables
        # KV caching for the latent recurrence.
        base = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=model_dtype,
            trust_remote_code=True,
            attn_implementation=attn_impl,
            low_cpu_mem_usage=True,
            use_cache=True,
            # Initialize directly on the active GPU to preserve the original
            # RoPE and Flash Attention execution path.
            device_map={"": torch.cuda.current_device()} if torch.cuda.is_available() else None,
        )

        # Gradient checkpointing is disabled because it forces use_cache=False.
        # The full latent graph is retained without windowed truncation.
        base.train()

        # A single LoRA adapter is active during latent reasoning. It is frozen
        # during answer decoding so that answer loss reaches it only through
        # the latent KV-cache graph.
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=list(target_modules),
            bias="none",
        )
        self.model = get_peft_model(base, lora_cfg)

        # Latent recurrence parameters.
        self.min_steps = min_steps
        self.max_steps = max_steps
        self.top_k = top_k
        self.base_temperature = base_temperature
        self.tau = tau

        # Cache the embedding layer used to construct relaxed tokens.
        _base = self.model.get_base_model() if hasattr(self.model, 'get_base_model') else self.model.base_model
        self.embeddings = _base.get_input_embeddings()

        # Cache the mean embedding norm instead of recomputing it at every step.
        with torch.no_grad():
            self._emb_target_norm = self.embeddings.weight.float().norm(p=2, dim=-1).mean()

        # Resolve the single vocabulary token used to stop latent recurrence.
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        self.stop_token = stop_token
        self.stop_token_id = tokenizer.convert_tokens_to_ids(stop_token)
        stop_token_is_unknown = (
            self.stop_token_id is None
            or (
                tokenizer.unk_token_id is not None
                and self.stop_token_id == tokenizer.unk_token_id
                and stop_token != tokenizer.unk_token
            )
        )
        if stop_token_is_unknown:
            if stop_token != "</think>":
                raise ValueError(
                    "stop_token must correspond to one token in the backbone "
                    f"vocabulary: {stop_token!r}"
                )
            print("Warning: </think> was not found; using the EOS token instead")
            self.stop_token = tokenizer.eos_token
            self.stop_token_id = tokenizer.eos_token_id
        print(
            f"Stop token: {self.stop_token!r} "
            f"(ID: {self.stop_token_id})"
        )

    def _has_flash_attn2(self):
        """Return whether Flash Attention 2 can be imported."""
        try:
            import flash_attn
            return True
        except ImportError:
            return False

    def _get_base_model(self):
        """Return the causal-language-model backbone under the PEFT wrapper."""
        return self.model.get_base_model() if hasattr(self.model, 'get_base_model') else self.model.base_model

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        """Ignore Trainer requests that conflict with persistent KV caching."""
        print("Warning: gradient checkpointing is disabled for KV-cache training")

    def soft_step_with_kv(
        self,
        hidden_state: torch.Tensor,
        past_key_values=None,
        attention_mask=None,   # (B, kv_len + 1), including prompt padding
        position_ids=None,     # (B, 1), current position for each sample
    ):
        """Run one relaxed latent step against the persistent KV cache.

        Returns:
            soft_embed: Weighted token embedding with shape ``(B, 1, H)``.
            should_stop_per_sample: Per-sample stop-token predictions.
            new_past_key_values: KV cache extended by the current step.
        """
        base_model = self._get_base_model()

        # Extend the current KV cache by one latent position.
        outputs = base_model.model(
            inputs_embeds=hidden_state,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=True,
            return_dict=True,
        )

        h_t = outputs.last_hidden_state[:, -1:, :]  # (B, 1, H)
        new_past_key_values = outputs.past_key_values

        # Project the current hidden state into token logits.
        logits = base_model.lm_head(h_t)  # (B, 1, V)

        # Determine stopping from the unclamped top-1 prediction.
        current_top1 = torch.argmax(logits[:, -1, :], dim=-1)  # (B,)
        should_stop_per_sample = (current_top1 == self.stop_token_id)  # (B,)

        # Clamp extreme values before the full-vocabulary softmax.
        logits = logits.clamp(-30.0, 30.0)

        # Construct each relaxed token by applying the base temperature over
        # the full vocabulary, selecting and renormalizing the top-k entries,
        # and applying Gumbel-Softmax to their log-probabilities.
        scaled_logits = logits.float() / self.base_temperature
        probs = F.softmax(scaled_logits, dim=-1)

        # Select and renormalize the top-k probabilities.
        top_probs, top_indices = torch.topk(probs, self.top_k, dim=-1)
        top_probs = top_probs / (top_probs.sum(dim=-1, keepdim=True) + 1e-7)

        # Apply Gumbel noise to the top-k log-probabilities.
        topk_logits = torch.log(top_probs.clamp(min=1e-12))
        gumbels = -torch.empty_like(topk_logits).exponential_().log()  # ~Gumbel(0,1)
        top_probs = ((topk_logits + gumbels) / self.tau).softmax(dim=-1)

        # Gather the top-k embeddings and form their weighted average.
        batch_size, seq_len, k = top_indices.shape
        top_indices_flat = top_indices.reshape(-1)                            # (B*1*top_k,)
        top_embeds_flat = F.embedding(top_indices_flat, self.embeddings.weight)  # (B*1*top_k, H)
        top_embeds = top_embeds_flat.reshape(batch_size, seq_len, k, -1)     # (B, 1, top_k, H)

        # Keep the relaxed embedding in the backbone embedding dtype.
        target_dtype = self.embeddings.weight.dtype
        soft_embed = (top_probs.unsqueeze(-1).to(target_dtype) * top_embeds).sum(dim=-2)  # (B, 1, H)

        # Match the cached mean norm of the backbone embedding table.
        with torch.no_grad():
            soft_embed_norm = soft_embed.float().norm(p=2, dim=-1, keepdim=True).detach() + 1e-6
        # The detached denominator prevents gradients through the scale factor.
        scale_factor = (self._emb_target_norm / soft_embed_norm).clamp(0.1, 10.0)
        soft_embed = soft_embed * scale_factor.to(target_dtype)

        # Clamp intermediate gradients propagated through the latent recurrence.
        if soft_embed.requires_grad:
            soft_embed.register_hook(lambda grad: torch.clamp(grad, min=-2.0, max=2.0))

        return soft_embed, should_stop_per_sample, new_past_key_values

    def single_pass_thinking(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor = None,
    ):
        """Build the full latent trajectory and return its differentiable cache."""
        batch_size = input_ids.size(0)
        device = input_ids.device
        base_model = self._get_base_model()

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)

        # Count non-padding prompt tokens for each sample.
        real_lengths = attention_mask.sum(dim=1)  # (B,)

        # Embed the left-padded prompts.
        input_embeds = self.embeddings(input_ids)  # (B, L_prompt, H)
        seq_len = input_embeds.size(1)

        # Record the left-padding boundary of each prompt.
        prompt_pad_lens = seq_len - real_lengths  # (B,)

        # Cache every prompt position except the final real token. Explicit
        # position IDs preserve the intended RoPE positions under left padding.
        if seq_len > 1:
            prefix_attn = attention_mask[:, :-1]
            prefix_pos_ids = (prefix_attn.long().cumsum(dim=-1) - 1).clamp(min=0)
            outputs = base_model.model(
                inputs_embeds=input_embeds[:, :-1, :],
                attention_mask=prefix_attn,
                position_ids=prefix_pos_ids,
                use_cache=True,
                return_dict=True,
            )
            past_key_values = outputs.past_key_values
        else:
            past_key_values = None

        # With left padding, the final real token is the last sequence position.
        h_t = input_embeds[:, -1:, :]  # (B, 1, H)

        # Begin recurrence at the position of each prompt's final real token.
        current_pos = real_lengths - 1  # (B,)

        stop_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)

        # Stop reason: 0 denotes max_steps; 1 denotes a stop-token prediction.
        stop_reason = torch.zeros(batch_size, dtype=torch.long, device=device)

        # Track the valid cache length at which each sample stops.
        real_kv_lengths = (real_lengths - 1).clamp(min=0)

        prompt_prefix_len = seq_len - 1

        for step in range(self.max_steps):
            # Mask the original left padding at the current recurrent step.
            kv_len_before = prompt_prefix_len + step
            step_total_len = kv_len_before + 1
            range_t = torch.arange(step_total_len, device=device).unsqueeze(0)  # (1, T)
            step_attn_mask = (range_t >= prompt_pad_lens.unsqueeze(1)).long()   # (B, T)

            # Supply each sample's current recurrent position.
            pos_ids = current_pos.unsqueeze(1)  # (B, 1)

            # Run one relaxed latent step.
            soft_embed, should_stop_per_sample, past_key_values = self.soft_step_with_kv(
                h_t, past_key_values,
                attention_mask=step_attn_mask,
                position_ids=pos_ids,
            )

            # Extend the valid cache length only for active samples.
            if HAS_CACHE_UTILS and hasattr(past_key_values, "key_cache"):
                current_kv_len = past_key_values.key_cache[0].size(2)
            elif HAS_CACHE_UTILS and hasattr(past_key_values, "get_seq_length"):
                current_kv_len = past_key_values.get_seq_length()
            elif isinstance(past_key_values, (tuple, list)):
                current_kv_len = past_key_values[0][0].size(2)
            else:
                current_kv_len = int(real_lengths.max().item()) + step

            real_kv_lengths = torch.where(
                stop_mask,
                real_kv_lengths,
                torch.full_like(real_kv_lengths, current_kv_len)
            )

            # Stopped samples keep their previous hidden state. Consequently,
            # torch.where routes their gradients to the retained state and
            # routes active samples to the new relaxed embedding.
            if step > 0:
                h_t = torch.where(
                    stop_mask.unsqueeze(1).unsqueeze(2),
                    h_t,
                    soft_embed
                )
            else:
                h_t = soft_embed

            # Advance positions only for active samples.
            current_pos = torch.where(stop_mask, current_pos, current_pos + 1)

            if step >= self.min_steps:
                newly_stopped_by_token = (~stop_mask) & should_stop_per_sample

                # Record newly observed hard stop-token predictions.
                stop_reason = torch.where(newly_stopped_by_token,
                                          torch.ones_like(stop_reason), stop_reason)

                stop_mask = stop_mask | should_stop_per_sample

            if stop_mask.all():
                break

        # Bound every valid cache length by the realized cache extent.
        if HAS_CACHE_UTILS and hasattr(past_key_values, "key_cache"):
            final_kv_len = past_key_values.key_cache[0].size(2)
        elif HAS_CACHE_UTILS and hasattr(past_key_values, "get_seq_length"):
            final_kv_len = past_key_values.get_seq_length()
        elif isinstance(past_key_values, (tuple, list)):
            final_kv_len = past_key_values[0][0].size(2)
        else:
            final_kv_len = int(real_lengths.max().item()) + self.max_steps

        min_kv_len = (real_lengths - 1).clamp(min=0)
        real_kv_lengths = torch.maximum(real_kv_lengths, min_kv_len)
        real_kv_lengths = torch.minimum(real_kv_lengths, torch.full_like(real_kv_lengths, final_kv_len))

        return (past_key_values, stop_reason, real_kv_lengths,
                current_pos, prompt_pad_lens)

    def forward(self, input_ids, attention_mask=None, labels=None,
                pad_token_id=None, answer_input_ids=None, **kwargs):
        """Run latent reasoning followed by answer-supervised decoding."""
        device = input_ids.device
        batch_size = input_ids.size(0)
        base_model = self._get_base_model()

        # Construct the full latent trajectory and its differentiable KV cache.
        (past_key_values, stop_reason, real_kv_lengths,
         current_pos, prompt_pad_lens) = self.single_pass_thinking(
            input_ids, attention_mask=attention_mask
        )

        loss_ans = torch.tensor(0.0, device=device)
        final_logits = None

        if labels is not None:
            labels = labels.to(device)
            if labels.dim() == 1:
                labels = labels.unsqueeze(1)

            # Embed the supplied answer sequence.
            if answer_input_ids is not None:
                answer_input_ids = answer_input_ids.to(device)
                if answer_input_ids.dim() == 1:
                    answer_input_ids = answer_input_ids.unsqueeze(0)
                answer_embeds = self.embeddings(answer_input_ids).to(self.embeddings.weight.dtype)
            else:
                pad_id = pad_token_id if pad_token_id is not None else 0
                labels_for_embed = torch.where(
                    labels == -100,
                    torch.full_like(labels, pad_id),
                    labels,
                )
                answer_embeds = self.embeddings(labels_for_embed).to(self.embeddings.weight.dtype)

            # Prepend one hard stop token to every answer sequence.
            stop_token_embeds = self.embeddings(
                torch.tensor([[self.stop_token_id]] * batch_size, device=device)
            ).to(self.embeddings.weight.dtype)
            full_answer_embeds = torch.cat([stop_token_embeds, answer_embeds], dim=1)  # (B, 1+L_ans, H)

            # Read the realized cache length across supported cache formats.
            if HAS_CACHE_UTILS and hasattr(past_key_values, "key_cache"):
                total_kv_len = past_key_values.key_cache[0].size(2)
            elif HAS_CACHE_UTILS and hasattr(past_key_values, "get_seq_length"):
                total_kv_len = past_key_values.get_seq_length()
            elif isinstance(past_key_values, (tuple, list)):
                total_kv_len = past_key_values[0][0].size(2)
            else:
                total_kv_len = 0

            answer_seq_len = full_answer_embeds.size(1)  # 1 + L_ans

            # Mask both original prompt padding and cache entries produced after
            # a sample has already emitted the configured stop token.
            total_seq_len = total_kv_len + answer_seq_len
            range_ans = torch.arange(total_seq_len, device=device).unsqueeze(0)  # (1, total_seq_len)
            not_left_pad = (range_ans >= prompt_pad_lens.unsqueeze(1))
            # Answer positions at or beyond total_kv_len are always valid.
            not_post_stop_garbage = (range_ans < real_kv_lengths.unsqueeze(1)) | (range_ans >= total_kv_len)
            attention_mask_ans = (not_left_pad & not_post_stop_garbage).long()  # (B, total_seq_len)

            # current_pos contains the first answer position for each sample.
            offsets = torch.arange(answer_seq_len, device=device).unsqueeze(0)  # (1, L_ans+1)
            position_ids = current_pos.unsqueeze(1) + offsets                   # (B, L_ans+1)

            # Match cached keys and values to the embedding dtype. This preserves
            # Flash Attention 2's query/key dtype requirement when an intermediate
            # layer has promoted cached tensors to float32.
            target_dtype = self.embeddings.weight.dtype
            if HAS_CACHE_UTILS and hasattr(past_key_values, "key_cache"):
                for _i in range(len(past_key_values.key_cache)):
                    if past_key_values.key_cache[_i].dtype != target_dtype:
                        past_key_values.key_cache[_i] = past_key_values.key_cache[_i].to(target_dtype)
                    if past_key_values.value_cache[_i].dtype != target_dtype:
                        past_key_values.value_cache[_i] = past_key_values.value_cache[_i].to(target_dtype)
            elif HAS_CACHE_UTILS and hasattr(past_key_values, "layers"):
                for layer in past_key_values.layers:
                    for attr in ("keys", "values", "key", "value"):
                        t = getattr(layer, attr, None)
                        if isinstance(t, torch.Tensor) and t.is_floating_point() and t.dtype != target_dtype:
                            setattr(layer, attr, t.to(target_dtype))
            elif isinstance(past_key_values, (tuple, list)):
                past_key_values = tuple(
                    (k.to(target_dtype), v.to(target_dtype))
                    for k, v in past_key_values
                )

            # Freeze LoRA parameters for answer decoding. The answer loss cannot
            # update them through the answer pass, but it can still backpropagate
            # through the latent KV cache created while LoRA was trainable.
            _frozen_params = []
            for p in self.model.parameters():
                if p.requires_grad:
                    _frozen_params.append(p)
                    p.requires_grad_(False)

            outputs = base_model.model(
                inputs_embeds=full_answer_embeds,
                past_key_values=past_key_values,
                attention_mask=attention_mask_ans,
                position_ids=position_ids,
                use_cache=False,
                return_dict=True,
            )

            answer_logits = base_model.lm_head(outputs.last_hidden_state).float()  # (B, 1+L_ans, V)

            # Standard causal shift: each retained logit predicts its aligned label.
            shift_logits = answer_logits[:, :-1, :].contiguous()  # (B, L_ans, V)
            shift_labels = labels.contiguous()                     # (B, L_ans)

            # Avoid supervising the first label twice after a predicted stop token.
            token_stopped_mask = (stop_reason == 1)  # (B,)
            if token_stopped_mask.any():
                shift_labels[token_stopped_mask, 0] = -100

            # Final-answer cross-entropy is the only training objective.
            loss_ans = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="mean",
            )

            final_logits = shift_logits[:, -1, :]

            # Restore trainability before backward traverses the latent cache graph.
            for p in _frozen_params:
                p.requires_grad_(True)

        # No auxiliary loss is added to the final-answer objective.
        loss = None
        if labels is not None:
            loss = loss_ans

        return loss, final_logits.detach() if final_logits is not None else None
