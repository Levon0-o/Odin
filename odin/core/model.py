import torch
from torch import nn
from torch.nn import functional as F

from odin.config import ModelConfig


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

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
            k = torch.cat((past_key, k), dim=2)
            v = torch.cat((past_value, v), dim=2)

        dropout_p = self.dropout.p if self.training else 0.0
        if past_length == 0:
            # Fused SDPA selects an optimized backend when the device/dtype supports it.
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


class FeedForward(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.d_model, 4 * cfg.d_model),
            nn.GELU(),
            nn.Linear(4 * cfg.d_model, cfg.d_model),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ff = FeedForward(cfg)

    def forward(self, x, past_key_value=None, use_cache=False):
        attention_output, present = self.attn(
            self.ln1(x),
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        x = x + attention_output
        x = x + self.ff(self.ln2(x))
        return x, present


class OdinModel(nn.Module):
    """Decoder-only Transformer trained from randomly initialized weights."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.position_embedding = nn.Embedding(cfg.context_length, cfg.d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg.n_layers)]
        )
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _forward(self, idx, targets=None, past_key_values=None, use_cache=False):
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

        positions = torch.arange(
            past_length, past_length + seq_len, device=idx.device
        )
        x = self.token_embedding(idx) + self.position_embedding(positions)[None, :, :]

        presents = []
        for layer_index, block in enumerate(self.blocks):
            layer_past = (
                past_key_values[layer_index]
                if past_key_values is not None
                else None
            )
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
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )
        return logits, loss, tuple(presents) if use_cache else None

    def forward(self, idx, targets=None):
        logits, loss, _ = self._forward(idx, targets=targets)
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
    def generate(self, idx, max_new_tokens=100, temperature=1.0, top_k=40):
        if idx.ndim != 2 or idx.shape[1] < 1:
            raise ValueError("Generation prompt must have shape [batch, non-empty sequence].")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative.")
        if max_new_tokens == 0:
            return idx

        was_training = self.training
        self.eval()
        past_key_values = None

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

        self.train(was_training)
        return idx
