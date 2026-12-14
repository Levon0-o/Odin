import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from odin.config import ModelConfig


class RMSNorm(nn.Module):
    """Root-mean-square normalization with a learned per-channel scale."""

    def __init__(self, width, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        inverse_rms = torch.rsqrt(
            x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps
        ).to(dtype=x.dtype)
        normalized = x * inverse_rms
        return normalized * self.weight.to(dtype=x.dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        if self.head_dim % 2 != 0:
            raise ValueError("attention head dimension must be even for rotary embeddings.")

        inverse_frequencies = 1.0 / (
            cfg.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float32)
                / self.head_dim
            )
        )
        self.register_buffer("inverse_frequencies", inverse_frequencies, persistent=False)

        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def _apply_rotary_embedding(self, value, start_position):
        """Rotate paired channels using absolute token positions, including KV-cache offsets."""
        seq_len = value.shape[2]
        positions = torch.arange(
            start_position,
            start_position + seq_len,
            device=value.device,
            dtype=torch.float32,
        )
        frequencies = torch.outer(
            positions,
            self.inverse_frequencies.to(device=value.device),
        )
        cos = frequencies.cos().to(dtype=value.dtype)[None, None, :, :]
        sin = frequencies.sin().to(dtype=value.dtype)[None, None, :, :]

        even = value[..., 0::2]
        odd = value[..., 1::2]
        rotated = torch.stack(
            (
                even * cos - odd * sin,
                even * sin + odd * cos,
            ),
            dim=-1,
        )
        return rotated.flatten(-2)

    def forward(self, x, past_key_value=None, use_cache=False):
        batch, seq_len, width = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        def split_heads(t):
            return t.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q, k, v = map(split_heads, (q, k, v))

        past_length = 0
        if past_key_value is not None:
            past_key, past_value = past_key_value
            past_length = past_key.shape[2]

        q = self._apply_rotary_embedding(q, past_length)
        k = self._apply_rotary_embedding(k, past_length)

        if past_key_value is not None:
            k = torch.cat((past_key, k), dim=2)
            v = torch.cat((past_value, v), dim=2)

        dropout_p = self.dropout.p if self.training else 0.0
        if x.device.type == "cpu":
            # Use explicit attention on CPU. Some Windows CPU builds of PyTorch
            # can crash inside the native SDPA kernel; this path is portable.
            total_length = k.shape[2]
            query_positions = torch.arange(
                past_length, past_length + seq_len, device=x.device
            )
            key_positions = torch.arange(total_length, device=x.device)
            causal_mask = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(
                ~causal_mask.unsqueeze(0).unsqueeze(0),
                torch.finfo(scores.dtype).min,
            )
            attention_weights = F.softmax(scores, dim=-1)
            attention_weights = F.dropout(
                attention_weights,
                p=dropout_p,
                training=self.training,
            )
            attended = torch.matmul(attention_weights, v)
        elif past_length == 0:
            attended = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=dropout_p,
                is_causal=True,
            )
        else:
            total_length = k.shape[2]
            query_positions = torch.arange(
                past_length, past_length + seq_len, device=x.device
            )
            key_positions = torch.arange(total_length, device=x.device)
            causal_mask = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
            attended = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=causal_mask.unsqueeze(0).unsqueeze(0),
                dropout_p=dropout_p,
                is_causal=False,
            )

        out = attended.transpose(1, 2).contiguous().view(batch, seq_len, width)
        present = (k, v) if use_cache else None
        return self.proj(out), present


class SwiGLU(nn.Module):
    """Gated feed-forward block with a parameter budget comparable to a 4x GELU MLP."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        target_width = int((8 * cfg.d_model) / 3)
        hidden_width = ((target_width + 7) // 8) * 8
        self.gate_proj = nn.Linear(cfg.d_model, hidden_width, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, hidden_width, bias=False)
        self.down_proj = nn.Linear(hidden_width, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        gated = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.dropout(self.down_proj(gated))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ff = SwiGLU(cfg)

    def forward(self, x, past_key_value=None, use_cache=False):
        attention_output, present = self.attn(
            self.norm1(x),
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        x = x + attention_output
        x = x + self.ff(self.norm2(x))
        return x, present


class OdinModel(nn.Module):
    """Decoder-only Transformer with RoPE, RMSNorm, SwiGLU and tied token embeddings."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg.n_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)

        # Share the same parameter for input token lookup and output token prediction.
        self.lm_head.weight = self.token_embedding.weight

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _forward(
        self, idx, targets=None, loss_mask=None,
        past_key_values=None, use_cache=False,
        activation_checkpointing=False,
    ):
        if not isinstance(activation_checkpointing, bool):
            raise TypeError("activation_checkpointing must be a boolean.")
        if activation_checkpointing and not self.training:
            raise ValueError("Activation checkpointing is only available during training.")
        if activation_checkpointing and (use_cache or past_key_values is not None):
            raise ValueError("Activation checkpointing cannot be combined with KV caching.")

        if idx.ndim != 2:
            raise ValueError("Input token IDs must have shape [batch, sequence].")

        batch, seq_len = idx.shape
        if seq_len < 1:
            raise ValueError("Input sequence must not be empty.")

        if past_key_values is not None and len(past_key_values) != self.cfg.n_layers:
            raise ValueError("past_key_values must contain one entry per Transformer layer.")

        past_length = 0
        if past_key_values is not None:
            past_length = past_key_values[0][0].shape[2]
        if past_length + seq_len > self.cfg.context_length:
            raise ValueError(
                f"Cached sequence length {past_length + seq_len} exceeds "
                f"context {self.cfg.context_length}."
            )

        x = self.token_embedding(idx)

        presents = []
        for layer_index, block in enumerate(self.blocks):
            layer_past = (
                past_key_values[layer_index]
                if past_key_values is not None
                else None
            )
            if activation_checkpointing:
                # Bind the current block as a default argument. Checkpoint
                # recomputes this closure during backward, after the loop has
                # advanced to later blocks.
                def run_block(hidden, current_block=block):
                    output, _ = current_block(
                        hidden,
                        past_key_value=None,
                        use_cache=False,
                    )
                    return output

                x = activation_checkpoint(
                    run_block,
                    x,
                    use_reentrant=False,
                    preserve_rng_state=True,
                )
                present = None
            else:
                x, present = block(
                    x,
                    past_key_value=layer_past,
                    use_cache=use_cache,
                )
            if use_cache:
                presents.append(present)

        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            if targets.shape != idx.shape:
                raise ValueError("Target shape must match input token shape.")
            if loss_mask is not None and loss_mask.shape != idx.shape:
                raise ValueError("Loss mask shape must match input token shape.")
            token_losses = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                reduction="none",
            )
            if loss_mask is None:
                loss = token_losses.mean()
            else:
                selected = loss_mask.reshape(-1).to(
                    device=token_losses.device, dtype=torch.bool
                )
                if not torch.any(selected):
                    raise ValueError("Loss mask must select at least one target token.")
                loss = token_losses[selected].mean()
        elif loss_mask is not None:
            raise ValueError("A loss mask requires target token IDs.")
        return logits, loss, tuple(presents) if use_cache else None

    def forward(
        self, idx, targets=None, loss_mask=None, activation_checkpointing=False
    ):
        logits, loss, _ = self._forward(
            idx,
            targets=targets,
            loss_mask=loss_mask,
            activation_checkpointing=activation_checkpointing,
        )
        return logits, loss

    def forward_with_cache(self, idx, past_key_values=None):
        """Forward new tokens and return updated per-layer attention key/value caches."""
        logits, _, presents = self._forward(
            idx,
            past_key_values=past_key_values,
            use_cache=True,
        )
        return logits, presents

    @torch.no_grad()
    def generate(
        self, idx, max_new_tokens=100, temperature=1.0, top_k=40,
        stop_sequences=None,
    ):
        if idx.ndim != 2 or idx.shape[1] < 1:
            raise ValueError("Generation prompt must have shape [batch, non-empty sequence].")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative.")
        if max_new_tokens == 0:
            return idx

        normalized_stops = []
        if stop_sequences is not None:
            if idx.shape[0] != 1:
                raise ValueError("Stop sequences currently require batch size 1.")
            for sequence in stop_sequences:
                normalized = tuple(int(token) for token in sequence)
                if not normalized:
                    raise ValueError("Stop sequences cannot be empty.")
                if any(token < 0 or token >= self.cfg.vocab_size for token in normalized):
                    raise ValueError("Stop sequence contains a token outside the vocabulary.")
                normalized_stops.append(normalized)

        was_training = self.training
        self.eval()
        past_key_values = None
        generated_tokens = []

        for _ in range(max_new_tokens):
            cache_is_full = (
                past_key_values is not None
                and past_key_values[0][0].shape[2] >= self.cfg.context_length
            )
            if past_key_values is None or cache_is_full:
                current_input = idx[:, -self.cfg.context_length:]
                logits, past_key_values = self.forward_with_cache(current_input)
            else:
                current_input = idx[:, -1:]
                logits, past_key_values = self.forward_with_cache(
                    current_input, past_key_values
                )

            next_logits = logits[:, -1, :] / max(float(temperature), 1e-5)
            if top_k is not None:
                k = min(int(top_k), next_logits.size(-1))
                if k < 1:
                    raise ValueError("top_k must be positive or None.")
                values, _ = torch.topk(next_logits, k)
                next_logits = next_logits.masked_fill(
                    next_logits < values[:, [-1]],
                    -float("inf"),
                )
            probabilities = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
            if normalized_stops:
                generated_tokens.append(int(next_token.item()))
                if any(
                    len(generated_tokens) >= len(sequence)
                    and tuple(generated_tokens[-len(sequence):]) == sequence
                    for sequence in normalized_stops
                ):
                    break

        self.train(was_training)
        return idx
