import torch
from torch import nn
import math

# Qwen3.8 config.initializer_range = 0.02
INIT_STD = 0.02

class Linear(nn.Module):
    # [Qwen3.8] trunc_normal(0, std) instead of the original Xavier-style sigma
    def __init__(self, in_features, out_features, device=None, dtype=None, std: float = INIT_STD):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype)) # row-major memory ordering

        sigma = std
        nn.init.trunc_normal_(self.weight, mean=0.0, std=sigma, a=-3*sigma, b=3*sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.T

class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.vocab_size = num_embeddings
        self.d_model = embedding_dim
        self.weight = nn.Parameter(torch.empty(self.vocab_size, self.d_model, device=device, dtype=dtype))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=INIT_STD, a=-3*INIT_STD, b=3*INIT_STD)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]

class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.gain = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, T, C)
        in_dtype = x.dtype
        x = x.to(torch.float32)
        # rms shape: (B, T, 1)
        rms = torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.eps)
        x = x / rms
        x = x.to(in_dtype)
        return self.gain * x  # (C,) -> (1, 1, C)

class ZeroCenteredRMSNorm(nn.Module):
    """Qwen3.8 zero-centered RMSNorm: out = x / rms(x) * (1 + w), w init 0."""
    def __init__(self, d_model: int, eps: float = 1e-6, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        x = x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        x = x * (1.0 + self.weight.to(torch.float32))
        return x.to(in_dtype)

class GatedRMSNorm(nn.Module):
    """Qwen3.8 gated RMSNorm: out = (x / rms(x)) * w * silu(z), w init 1."""
    def __init__(self, d_model: int, eps: float = 1e-6, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        x = x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        x = self.weight * x.to(in_dtype)
        x = x * silu(gate.to(torch.float32))
        return x.to(in_dtype)

def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)

def relu(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x > 0, x, torch.zeros_like(x))

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)  # gate
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)  # value
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, T, C)
        x1 = self.w1(x)
        x3 = self.w3(x)
        x = silu(x1) * x3
        x = self.w2(x)
        return x

class RoPE_llama(nn.Module):
    """Llama-style RoPE with a precomputed cache.

    Inputs:
      x: (..., seq_len, d_k)
      token_positions: (..., seq_len) or (seq_len,)
    Outputs:
      (..., seq_len, d_k)
    """
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        assert d_k % 2 == 0, "RoPE requires d_k to be even."
        self.theta = float(theta)
        self.d_k = int(d_k)
        self.max_seq_len = int(max_seq_len)
        self.device = device

        p = torch.arange(0, d_k // 2, dtype=torch.float64, device=device)
        inv_freq = 1.0 / (self.theta ** (2.0 * p / d_k))

        # float64 buffers are not supported on mps
        inv_freq = inv_freq.to(torch.float32)

        positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)  # (L,)
        angles = torch.einsum("i,j->ij", positions, inv_freq)  # (L, d_k/2)

        # persistent=False: recomputable, so not stored in the checkpoint
        self.register_buffer("cos_cached", angles.cos(), persistent=False)  # (L, d_k/2)
        self.register_buffer("sin_cached", angles.sin(), persistent=False)  # (L, d_k/2)

    @staticmethod
    def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """
        x:   (..., seq_len, d_k)
        cos: (..., seq_len, d_k/2)
        sin: (..., seq_len, d_k/2)
        """
        x_even = x[..., 0::2]  # (..., seq_len, d_k/2)
        x_odd  = x[..., 1::2]  # (..., seq_len, d_k/2)

        out_even = x_even * cos - x_odd * sin
        out_odd  = x_even * sin + x_odd * cos

        out = torch.empty_like(x)
        out[..., 0::2] = out_even
        out[..., 1::2] = out_odd
        return out

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        """
        x: (..., seq_len, d_k)
        token_positions: (seq_len,) or (..., seq_len)
        """
        assert x.size(-1) == self.d_k, f"Expected last dim d_k={self.d_k}, got {x.size(-1)}"
        seq_len = x.size(-2)

        if token_positions is None:
            token_positions = torch.arange(seq_len, device=x.device, dtype=torch.long)
        else:
            token_positions = token_positions.to(device=x.device, dtype=torch.long)

        max_pos = int(token_positions.max().item()) if token_positions.numel() > 0 else 0
        if max_pos >= self.max_seq_len:
            raise ValueError(
                f"token_positions has max={max_pos}, but max_seq_len={self.max_seq_len}. "
                "Please increase max_seq_len in RoPE init."
            )

        cos = self.cos_cached.index_select(0, token_positions.reshape(-1)).reshape(*token_positions.shape, -1)
        sin = self.sin_cached.index_select(0, token_positions.reshape(-1)).reshape(*token_positions.shape, -1)

        if cos.shape[-2] != seq_len:
            raise ValueError(f"token_positions seq dim {cos.shape[-2]} != x seq_len {seq_len}")

        cos = cos.to(dtype=x.dtype)
        sin = sin.to(dtype=x.dtype)

        return self._apply_rope(x, cos, sin)

class RoPE(nn.Module):
    """Lazy / auto-expanding RoPE: no max_seq_len at init, the cos/sin cache grows on demand."""
    def __init__(self, theta: float, d_k: int, device=None):
        super().__init__()
        assert d_k % 2 == 0, "RoPE requires d_k to be even."
        self.theta = float(theta)
        self.d_k = int(d_k)
        self.device = device

        p = torch.arange(0, d_k // 2, dtype=torch.float64, device=device)
        inv_freq = 1.0 / (self.theta ** (2.0 * p / d_k))

        # float64 buffers are not supported on mps
        self.register_buffer("inv_freq", inv_freq.to(torch.float32), persistent=False)  # (d_k/2,)

        self.register_buffer("cos_cached", torch.empty(0, d_k // 2, dtype=torch.float32, device=device), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0, d_k // 2, dtype=torch.float32, device=device), persistent=False)

    @staticmethod
    def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """
        x:   (..., seq_len, d_k)
        cos: (..., seq_len, d_k/2)
        sin: (..., seq_len, d_k/2)
        """
        x_even = x[..., 0::2]  # (..., seq_len, d_k/2)
        x_odd  = x[..., 1::2]  # (..., seq_len, d_k/2)

        out_even = x_even * cos - x_odd * sin
        out_odd  = x_even * sin + x_odd * cos

        out = torch.empty_like(x)
        out[..., 0::2] = out_even
        out[..., 1::2] = out_odd
        return out

    @torch.no_grad()
    def _maybe_extend_cache(self, needed_len: int, device: torch.device):
        cur_len = int(self.cos_cached.size(0))
        if needed_len <= cur_len:
            return

        new_positions = torch.arange(cur_len, needed_len, dtype=torch.float32, device=device)  # (ΔL,)
        inv_freq = self.inv_freq.to(device=device)
        angles = torch.einsum("i,j->ij", new_positions, inv_freq) # (ΔL, d_k/2)

        new_cos = angles.cos().to(dtype=torch.float32)  # (ΔL, d_k/2)
        new_sin = angles.sin().to(dtype=torch.float32)

        if self.cos_cached.device != device:
            self.cos_cached = self.cos_cached.to(device=device)
            self.sin_cached = self.sin_cached.to(device=device)

        if cur_len == 0:
            self.cos_cached = new_cos
            self.sin_cached = new_sin
        else:
            self.cos_cached = torch.cat([self.cos_cached, new_cos], dim=0)
            self.sin_cached = torch.cat([self.sin_cached, new_sin], dim=0)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None) -> torch.Tensor:
        """
        x: (..., seq_len, d_k)
        token_positions: (seq_len,) or (..., seq_len)
        """
        assert x.size(-1) == self.d_k, f"Expected last dim d_k={self.d_k}, got {x.size(-1)}"
        seq_len = x.size(-2)

        if token_positions is None:
            token_positions = torch.arange(seq_len, device=x.device, dtype=torch.long)
        else:
            token_positions = token_positions.to(device=x.device, dtype=torch.long)

        max_pos = int(token_positions.max().item()) if token_positions.numel() > 0 else 0
        needed_len = max_pos + 1
        self._maybe_extend_cache(needed_len=needed_len, device=x.device)

        cos = self.cos_cached.index_select(0, token_positions.reshape(-1)).reshape(*token_positions.shape, -1)
        sin = self.sin_cached.index_select(0, token_positions.reshape(-1)).reshape(*token_positions.shape, -1)

        if cos.shape[-2] != seq_len:
            raise ValueError(f"token_positions seq dim {cos.shape[-2]} != x seq_len {seq_len}")

        cos = cos.to(dtype=x.dtype)
        sin = sin.to(dtype=x.dtype)

        return self._apply_rope(x, cos, sin)


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Softmax over `dim`, max-subtracted for numerical stability."""
    x_normalized = x - x.max(dim=dim, keepdim=True).values

    x_exp = x_normalized.exp()

    return x_exp / x_exp.sum(dim=dim, keepdim=True)

def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
    """
    q: (..., seq_len_q, d_q)
    k: (..., seq_len_k, d_k)
    v: (..., seq_len_v, d_v)
    mask: boolean, (seq_len, seq_len)
    returns: (..., seq_len_q, d_v)
    """
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))

    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    attn_weights = softmax(scores, dim=-1)

    return attn_weights @ v

def scaled_dot_product_attention_einsum(q, k, v, mask=None):
    """einsum version of scaled_dot_product_attention. Not used in the final model."""
    scores = torch.einsum('...nd, ...md -> ...nm', q, k) / math.sqrt(k.size(-1))  # (..., n, m)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    attn_weights = softmax(scores, dim=-1)

    return torch.einsum('...nm, ...mv -> ...nv', attn_weights, v) # (..., n, d_v)

class CausalSelfAttention(nn.Module):
    """
    Causal multi-head self-attention. Not used in the final model.
    """
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        self.d_model = d_model
        self.n_head = n_head

        self.qkv_proj = Linear(self.d_model, 3 * self.d_model)
        self.out_proj = Linear(self.d_model, self.d_model)

    def forward(self, x: torch.Tensor):
        """
        x: (batch, seq_len, d_model)
        """
        B, T, C = x.size()

        qkv = self.qkv_proj(x) # (batch, seq_len, 3 * d_model)
        q, k, v = qkv.split(self.d_model, dim=-1) # each (batch, seq_len, d_model)

        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (batch, n_head, seq_len, head_size)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (batch, n_head, seq_len, head_size)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (batch, n_head, seq_len, head_size)

        attn_mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))

        attn_output = scaled_dot_product_attention(q, k, v, mask=attn_mask) # (batch, n_head, seq_len, head_size)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, C) # (batch, seq_len, d_model) <- `concatenation` operation
        y = self.out_proj(attn_output) # (batch, seq_len, d_model)
        
        return y

class CausalSelfAttention_RoPE(nn.Module):
    def __init__(self, d_model: int, n_head: int, theta: float = 10000.0):
        super().__init__()
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head

        self.qkv_proj = Linear(self.d_model, 3 * self.d_model)
        self.out_proj = Linear(self.d_model, self.d_model)

        self.rope = RoPE(theta=theta, d_k=self.head_dim)
    
    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None):
        B, T, C = x.size()

        qkv = self.qkv_proj(x) # (batch, seq_len, 3 * d_model)
        q, k, v = qkv.split(self.d_model, dim=-1) # each is (batch, seq_len, d_model)

        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (batch, n_head, seq_len, head_size)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (batch, n_head, seq_len, head_size)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (batch, n_head, seq_len, head_size)

        if token_positions is None:
            token_positions = torch.arange(T, device=x.device).unsqueeze(0)  # (1,T)
        elif token_positions.ndim == 1:
            token_positions = token_positions.unsqueeze(0)  # (1,T)

        q = self.rope(q, token_positions)  # (B,H,T,hd)
        k = self.rope(k, token_positions)

        attn_mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))

        attn_output = scaled_dot_product_attention(q, k, v, mask=attn_mask) # (batch, n_head, seq_len, head_size)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, C) # (batch, seq_len, d_model) <- `concatenation` operation
        y = self.out_proj(attn_output) # (batch, seq_len, d_model)
        
        return y

class Block_Qwen3Dense(nn.Module):
    """Qwen3.0 dense Block, kept for reference; the Qwen3.8 model uses DecoderLayer below."""
    def __init__(self, d_model: int, n_head: int, d_ff: int, theta: float = 10000.0):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = CausalSelfAttention_RoPE(d_model, n_head, theta)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), token_positions=token_positions)
        x = x + self.ffn(self.ffn_norm(x))
        return x

class Transformer_Qwen3Dense(nn.Module):
    """Qwen3.0 dense Transformer, kept for reference. The training script uses `Transformer` (Qwen3.8) below."""
    def __init__(self, d_model: int, n_head: int, d_ff: int, theta: float, vocab_size: int, context_length: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([
            Block_Qwen3Dense(d_model, n_head, d_ff, theta)
            for _ in range(num_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.context_length = context_length
        self.embedding = Embedding(vocab_size, d_model)
        self.lm_head = Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        B, T = x.shape
        assert T <= self.context_length, f"Cannot forward sequence of length {T}, context length is only {self.context_length}"

        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x, token_positions=token_positions)
        x = self.norm(x)
        logits = self.lm_head(x)
        return logits


# =====================================================================================================
# [Qwen3.8] new architecture components
# =====================================================================================================

def softplus(x: torch.Tensor) -> torch.Tensor:
    """[Qwen3.8] softplus(x) = log(1 + e^x), stable form: max(x, 0) + log1p(e^{-|x|})."""
    return relu(x) + torch.log1p(torch.exp(-torch.abs(x)))

def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    """[Qwen3.8] x / sqrt(sum(x^2) + eps)."""
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)

def repeat_kv(x: torch.Tensor, n_rep: int, dim: int) -> torch.Tensor:
    """[Qwen3.8] GQA: each KV head serves n_rep consecutive Q heads."""
    if n_rep == 1:
        return x
    return torch.repeat_interleave(x, n_rep, dim=dim)   # repeat_interleave -> "aabbcc"; repeat -> "abcabc"

class PartialRoPE(nn.Module):
    """[Qwen3.8] Partial RoPE, rotate_half (NeoX) style.

    Rotates only the first rotary_dim = head_dim * partial_rotary_factor dims and passes the rest through.
    rotate_half pairs (x[i], x[i + d/2]) instead of adjacent dims (x[2i], x[2i+1]).
    """
    def __init__(self, head_dim: int, theta: float = 10_000_000.0, partial_rotary_factor: float = 0.25, device=None):
        super().__init__()
        rotary_dim = int(head_dim * partial_rotary_factor)
        rotary_dim -= rotary_dim % 2
        assert rotary_dim > 0, "rotary_dim must be > 0"
        self.head_dim = head_dim
        self.rotary_dim = rotary_dim
        self.theta = float(theta)

        p = torch.arange(0, rotary_dim, 2, dtype=torch.float64, device=device)
        inv_freq = 1.0 / (self.theta ** (p / rotary_dim))  # (rotary_dim/2,)
        self.register_buffer("inv_freq", inv_freq.to(torch.float32), persistent=False)
        self.register_buffer("cos_cached", torch.empty(0, rotary_dim, dtype=torch.float32, device=device), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0, rotary_dim, dtype=torch.float32, device=device), persistent=False)

    @torch.no_grad()
    def _maybe_extend_cache(self, needed_len: int, device: torch.device):
        if self.cos_cached.size(0) >= needed_len and self.cos_cached.device == device:
            return
        positions = torch.arange(needed_len, dtype=torch.float32, device=device)
        freqs = torch.einsum("i,j->ij", positions, self.inv_freq.to(device))  # (L, rotary_dim/2)
        emb = torch.cat([freqs, freqs], dim=-1)                                # (L, rotary_dim), rotate_half layout
        self.cos_cached = emb.cos()
        self.sin_cached = emb.sin()

    def forward(self, token_positions: torch.Tensor, device: torch.device, dtype: torch.dtype):
        """token_positions: (T,) or (B, T) -> cos, sin of shape (T, rotary_dim) or (B, T, rotary_dim)"""
        token_positions = token_positions.to(device=device, dtype=torch.long)
        needed_len = int(token_positions.max().item()) + 1 if token_positions.numel() > 0 else 1
        self._maybe_extend_cache(needed_len, device)
        cos = self.cos_cached[token_positions].to(dtype)
        sin = self.sin_cached[token_positions].to(dtype)
        return cos, sin

    @staticmethod
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    @staticmethod
    def apply(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """x: (B, H, T, head_dim); cos/sin: (T, rotary_dim) or (B, T, rotary_dim)"""
        if cos.ndim == 3:  # (B, T, r) -> (B, 1, T, r) to broadcast over heads
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        rotary_dim = cos.shape[-1]
        x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
        x_rot = x_rot * cos + PartialRoPE.rotate_half(x_rot) * sin
        return torch.cat([x_rot, x_pass], dim=-1)


class GatedAttention(nn.Module):
    """[Qwen3.8] Gated full softmax attention, one per full_attention_interval layers.

    Changes vs CausalSelfAttention_RoPE: GQA, head_dim decoupled from d_model,
    q_proj emits query + per-element output gate (attn_out * sigmoid(gate)), QK-Norm before RoPE, Partial RoPE.
    """
    def __init__(self, d_model: int, n_head: int, n_kv_head: int, head_dim: int, eps: float = 1e-6):
        super().__init__()
        assert n_head % n_kv_head == 0, "n_head must be divisible by n_kv_head"
        self.d_model = d_model
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.head_dim = head_dim
        self.n_rep = n_head // n_kv_head

        self.q_proj = Linear(d_model, n_head * head_dim * 2)  # query + gate
        self.k_proj = Linear(d_model, n_kv_head * head_dim)
        self.v_proj = Linear(d_model, n_kv_head * head_dim)
        self.o_proj = Linear(n_head * head_dim, d_model)
        self.q_norm = ZeroCenteredRMSNorm(head_dim, eps=eps)
        self.k_norm = ZeroCenteredRMSNorm(head_dim, eps=eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape

        # official layout: per head, q_proj emits [query(head_dim), gate(head_dim)]
        q_and_gate = self.q_proj(x).view(B, T, self.n_head, 2 * self.head_dim)
        q, gate = q_and_gate.split(self.head_dim, dim=-1)        # each (B, T, H, hd)
        gate = gate.reshape(B, T, self.n_head * self.head_dim)

        q = self.q_norm(q).transpose(1, 2)                                                   # (B, H, T, hd)
        k = self.k_norm(self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim)).transpose(1, 2)  # (B, Hkv, T, hd)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)              # (B, Hkv, T, hd)

        q = PartialRoPE.apply(q, cos, sin)
        k = PartialRoPE.apply(k, cos, sin)

        k = repeat_kv(k, self.n_rep, dim=1)  # (B, H, T, hd)
        v = repeat_kv(v, self.n_rep, dim=1)

        attn_mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
        attn_output = scaled_dot_product_attention(q, k, v, mask=attn_mask)   # (B, H, T, hd)
        attn_output = attn_output.transpose(1, 2).reshape(B, T, self.n_head * self.head_dim)

        attn_output = attn_output * torch.sigmoid(gate)  # output gating
        return self.o_proj(attn_output)


def causal_depthwise_conv1d(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """[Qwen3.8] Causal depthwise conv1d, written without nn.Conv1d.

    x: (B, T, C), weight: (C, K)
    out[t, c] = sum_j weight[c, j] * x[t - (K-1) + j, c], zero-padded for t < 0
    """
    B, T, C = x.shape
    K = weight.shape[-1]
    x_pad = torch.cat([x.new_zeros(B, K - 1, C), x], dim=1)  # (B, T+K-1, C)
    out = x_pad[:, 0:T] * weight[:, 0]
    for j in range(1, K):
        out = out + x_pad[:, j:j + T] * weight[:, j]
    return out


def invert_unit_lower_triangular(A: torch.Tensor) -> torch.Tensor:
    """[Qwen3.8] (I + A)^{-1} for strictly lower-triangular A of shape (..., C, C), C a power of 2.

    Bottom-up block inverse, matmul only:
      [[L11, 0], [L21, L22]]^{-1} = [[X11, 0], [-X22 L21 X11, X22]]
    starting from 1x1 blocks (inverse = 1), log2(C) merge rounds. Exact, no series approximation.
    """
    C = A.shape[-1]
    assert C & (C - 1) == 0, "chunk_size must be a power of 2"
    batch = A.shape[:-2]
    X = torch.ones(*batch, C, 1, 1, dtype=A.dtype, device=A.device)   # (..., C, 1, 1)
    b = 1
    while b < C:
        n2 = C // (2 * b)
        # diagonal 2b x 2b blocks: (..., n2, 2b, 2b); its lower-left b x b sub-block is L21
        blocks = torch.diagonal(A.reshape(*batch, n2, 2 * b, n2, 2 * b), dim1=-4, dim2=-2).movedim(-1, -3)
        L21 = blocks[..., b:, :b]
        X11, X22 = X[..., 0::2, :, :], X[..., 1::2, :, :]
        X21 = -(X22 @ L21 @ X11)
        top = torch.cat([X11, torch.zeros_like(X11)], dim=-1)
        bottom = torch.cat([X21, X22], dim=-1)
        X = torch.cat([top, bottom], dim=-2)   # (..., n2, 2b, 2b)
        b *= 2
    return X.squeeze(-3)


def chunk_gated_delta_rule(q, k, v, g, beta, chunk_size: int = 64, use_qk_l2norm: bool = True):
    """[Qwen3.8] Chunkwise-parallel gated delta rule.

    Recurrence, per head (state S is d_k x d_v):
        S_t = exp(g_t) * S_{t-1}
        S_t = S_t + beta_t * k_t (v_t - S_t^T k_t)^T
        o_t = S_t^T q_t
    Within a chunk the UT/WY transform makes this parallel; only the state is passed chunk to chunk.

    q, k: (B, T, H, dk)   (L2 norm applied inside in fp32 when use_qk_l2norm=True)
    v:    (B, T, H, dv)
    g:    (B, T, H)  log-space decay, <= 0
    beta: (B, T, H)  write strength in (0, 1)
    returns: (B, T, H, dv)
    """
    in_dtype = q.dtype
    B, T, H, dk = k.shape
    dv = v.shape[-1]
    # (B, H, T, ·), all math in fp32
    q, k, v = [t.transpose(1, 2).to(torch.float32) for t in (q, k, v)]
    beta, g = [t.transpose(1, 2).to(torch.float32) for t in (beta, g)]
    if use_qk_l2norm:
        q, k = l2norm(q, dim=-1, eps=1e-6), l2norm(k, dim=-1, eps=1e-6)
    q = q * (dk ** -0.5)

    # pad T up to a multiple of chunk_size
    pad = (chunk_size - T % chunk_size) % chunk_size
    if pad > 0:
        q = torch.cat([q, q.new_zeros(B, H, pad, dk)], dim=2)
        k = torch.cat([k, k.new_zeros(B, H, pad, dk)], dim=2)
        v = torch.cat([v, v.new_zeros(B, H, pad, dv)], dim=2)
        beta = torch.cat([beta, beta.new_zeros(B, H, pad)], dim=2)
        g = torch.cat([g, g.new_zeros(B, H, pad)], dim=2)
    N = (T + pad) // chunk_size
    C = chunk_size

    k_beta = k * beta.unsqueeze(-1)
    v_beta = v * beta.unsqueeze(-1)
    q, k, k_beta, v_beta = [t.reshape(B, H, N, C, t.shape[-1]) for t in (q, k, k_beta, v_beta)]
    g = g.reshape(B, H, N, C).cumsum(dim=-1)   # (B, H, N, C)

    strictly_upper = torch.ones(C, C, dtype=torch.bool, device=q.device).triu(1)
    # decay[i, j] = exp(G_i - G_j) for j <= i, 0 above the diagonal
    decay = (g.unsqueeze(-1) - g.unsqueeze(-2)).masked_fill(strictly_upper, float("-inf")).exp()

    # UT transform: solve (I + A) X = RHS, A_ij = beta_i (k_i·k_j) exp(G_i - G_j), j < i
    A = ((k_beta @ k.transpose(-1, -2)) * decay).tril(-1)
    T_inv = invert_unit_lower_triangular(A)
    new_values = T_inv @ v_beta
    k_cumdecay = T_inv @ (k_beta * g.exp().unsqueeze(-1))

    intra_chunk_attn = (q @ k.transpose(-1, -2)) * decay     # (B, H, N, C, C)
    q_decayed = q * g.exp().unsqueeze(-1)
    k_decayed = k * (g[..., -1:] - g).exp().unsqueeze(-1)
    chunk_decay = g[..., -1].exp()[..., None, None]          # (B, H, N, 1, 1)

    S = q.new_zeros(B, H, dk, dv)
    outs = []
    for i in range(N):  # serial across chunks
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ S
        outs.append(q_decayed[:, :, i] @ S + intra_chunk_attn[:, :, i] @ v_new)
        S = S * chunk_decay[:, :, i] + k_decayed[:, :, i].transpose(-1, -2) @ v_new

    o = torch.stack(outs, dim=2).reshape(B, H, N * C, dv)[:, :, :T]
    return o.transpose(1, 2).contiguous().to(in_dtype)


def recurrent_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm: bool = True):
    """[Qwen3.8] Per-token recurrent reference, for correctness checks only. Same shapes as above."""
    in_dtype = q.dtype
    B, T, H, dk = k.shape
    dv = v.shape[-1]
    q, k, v = [t.transpose(1, 2).to(torch.float32) for t in (q, k, v)]
    beta, g = [t.transpose(1, 2).to(torch.float32) for t in (beta, g)]
    if use_qk_l2norm:
        q, k = l2norm(q, dim=-1, eps=1e-6), l2norm(k, dim=-1, eps=1e-6)
    q = q * (dk ** -0.5)
    S = q.new_zeros(B, H, dk, dv)
    outs = []
    for t in range(T):
        S = S * g[:, :, t].exp()[..., None, None]                    # decay
        kv_mem = (S * k[:, :, t].unsqueeze(-1)).sum(dim=-2)          # (B, H, dv)
        delta = (v[:, :, t] - kv_mem) * beta[:, :, t].unsqueeze(-1)  # (B, H, dv)
        S = S + k[:, :, t].unsqueeze(-1) * delta.unsqueeze(-2)       # (B, H, dk, dv)
        outs.append((S * q[:, :, t].unsqueeze(-1)).sum(dim=-2))      # (B, H, dv)
    o = torch.stack(outs, dim=2)    # (B, Hv, T, dv)
    return o.transpose(1, 2).contiguous().to(in_dtype)


class GatedDeltaNet(nn.Module):
    """[Qwen3.8] Gated DeltaNet linear attention, 3 of every 4 layers.

    forward:
      1. qkv = in_proj_qkv(x) -> causal depthwise conv1d -> SiLU -> split into q, k, v
      2. z = in_proj_z(x)                                   output gate for GatedRMSNorm
         beta = sigmoid(in_proj_b(x))                       write strength, one scalar per value head
         g = -exp(A_log) * softplus(in_proj_a(x) + dt_bias) log-space decay, Mamba2-style
      3. L2 norm on q, k; repeat q/k heads when there are more value heads than key heads
      4. chunk_gated_delta_rule -> o
      5. o = GatedRMSNorm(o, z) per head -> out_proj
    """
    def __init__(self, d_model: int, num_k_heads: int, num_v_heads: int, head_k_dim: int, head_v_dim: int,
                 conv_kernel_size: int = 4, eps: float = 1e-6, chunk_size: int = 64):
        super().__init__()
        assert num_v_heads % num_k_heads == 0, "num_v_heads must be divisible by num_k_heads"
        self.d_model = d_model
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.key_dim = num_k_heads * head_k_dim
        self.value_dim = num_v_heads * head_v_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.chunk_size = chunk_size

        self.in_proj_qkv = Linear(d_model, self.conv_dim)
        self.in_proj_z = Linear(d_model, self.value_dim)
        self.in_proj_b = Linear(d_model, num_v_heads)
        self.in_proj_a = Linear(d_model, num_v_heads)

        # depthwise conv weight (conv_dim, K), no bias; init matches torch Conv1d: U(-1/sqrt(K), 1/sqrt(K))
        bound = 1.0 / math.sqrt(conv_kernel_size)
        self.conv1d_weight = nn.Parameter(torch.empty(self.conv_dim, conv_kernel_size).uniform_(-bound, bound))

        # dt sampled log-uniformly in [0.001, 0.1] (FLA's original scheme), then dt_bias = softplus^{-1}(dt),
        # so initial g lies in (-1.6, 0) and heads span a range of memory horizons.
        # Neither this nor A_log gets weight decay (see train_model.get_param_groups).
        dt = torch.exp(torch.rand(num_v_heads) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))   # softplus^{-1}(dt)
        self.A_log = nn.Parameter(torch.log(torch.empty(num_v_heads).uniform_(0.01, 16)))

        self.gated_norm = GatedRMSNorm(head_v_dim, eps=eps)
        self.out_proj = Linear(self.value_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape

        mixed_qkv = silu(causal_depthwise_conv1d(self.in_proj_qkv(x), self.conv1d_weight))
        q, k, v = mixed_qkv.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.reshape(B, T, self.num_k_heads, self.head_k_dim)
        k = k.reshape(B, T, self.num_k_heads, self.head_k_dim)
        v = v.reshape(B, T, self.num_v_heads, self.head_v_dim)                              # (B, T, H_v, d_v)

        z = self.in_proj_z(x).reshape(B, T, self.num_v_heads, self.head_v_dim)
        beta = torch.sigmoid(self.in_proj_b(x))                                                 # (B, T, H_v)
        g = -self.A_log.float().exp() * softplus(self.in_proj_a(x).float() + self.dt_bias)      # (B, T, H_v)

        n_rep = self.num_v_heads // self.num_k_heads
        q = repeat_kv(q, n_rep, dim=2)      # (B, T, H_k, d_k) -> (B, T, H_k*n_rep, d_k), where H_k*n_rep = H_v
        k = repeat_kv(k, n_rep, dim=2)      # (B, T, H_v, d_k)

        # L2 norm on q, k happens inside the kernel (fp32); output dtype matches input
        o = chunk_gated_delta_rule(q, k, v, g, beta, chunk_size=self.chunk_size, use_qk_l2norm=True)    # (B, T, Hv, dv)
        o = self.gated_norm(o, z).reshape(B, T, self.value_dim)
        return self.out_proj(o)


class MoERouter(Linear):
    """[Qwen3.8] Top-k softmax router.

    probs = softmax(x W^T) over all experts, take top-k, renormalize the top-k weights to sum to 1.
    After init each expert's routing vector is rescaled to a common L2 norm, so no expert is favored
    before training starts. Subclasses Linear to keep the parameter name `gate.weight`.
    """
    def __init__(self, d_model: int, num_experts: int, top_k: int):
        super().__init__(d_model, num_experts)   # weight: (E, D)
        self.num_experts = num_experts
        self.top_k = top_k
        with torch.no_grad():
            self.weight.copy_(   # (E, D) rows -> norm INIT_STD * sqrt(D)
                self.weight / self.weight.norm(dim=-1, keepdim=True) * (INIT_STD * math.sqrt(d_model))
            )

    def forward(self, x: torch.Tensor):
        """
        x: (N, D) 
            -> router_logits (N, E)
            -> topk_weights  (N, k)
            -> topk_idx      (N, k)
        """
        router_logits = super().forward(x) # (N, D) @ (D, E) -> (N, E)
        probs = softmax(router_logits.float(), dim=-1)  # (N, E)
        topk_weights, topk_idx = torch.topk(probs, self.top_k, dim=-1) # (N, k), (N, k)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True) # (N, k)
        return router_logits, topk_weights.to(x.dtype), topk_idx
        # router_logits is passed up to the aux loss


class MoEExperts(nn.Module):
    """[Qwen3.8] A pool of SwiGLU experts stored as 3D tensors.

    gate_up_proj: (E, 2*d_ff, D), down_proj: (E, D, d_ff). Each token goes through its top-k experts.
    Teaching implementation: a Python loop over experts. Real training uses grouped GEMM / fused kernels plus
    expert parallelism. Same math, much slower.
    """
    def __init__(self, d_model: int, d_ff: int, num_experts: int):
        super().__init__()
        self.num_experts = num_experts
        self.d_ff = d_ff
        self.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * d_ff, d_model))   # (E, 2*d_ff, D)
        self.down_proj = nn.Parameter(torch.empty(num_experts, d_model, d_ff))          # (E, D, d_ff)
        for p in (self.gate_up_proj, self.down_proj):
            nn.init.trunc_normal_(p, mean=0.0, std=INIT_STD, a=-3*INIT_STD, b=3*INIT_STD)

    def forward(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        N, D = x.shape # N = B*T
        k = topk_idx.shape[-1]
        out = torch.zeros_like(x)           # (N, D)
        flat_expert = topk_idx.reshape(-1)                                       # (N*k,)
        flat_token = torch.arange(N, device=x.device).repeat_interleave(k)       # (N*k,)
        flat_weight = topk_weights.reshape(-1)                                   # (N*k,)

        # bucket tokens by expert once, instead of scanning everything per expert
        order = torch.argsort(flat_expert)
        counts = torch.bincount(flat_expert, minlength=self.num_experts).tolist() # tokens per expert
        sorted_token = flat_token[order]
        sorted_weight = flat_weight[order]

        start = 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            tok = sorted_token[start:start + cnt] # (cnt,)

            h = x[tok] @ self.gate_up_proj[e].T                     # (cnt, D) @ (D, 2*d_ff) -> (cnt, 2*d_ff)
            gate, up = h.split(self.d_ff, dim=-1)
            h = (silu(gate) * up) @ self.down_proj[e].T             # (cnt, 2*d_ff) @ (2*d_ff, D) -> (cnt, D)

            h = h * sorted_weight[start:start + cnt].unsqueeze(-1)  # (cnt, D)

            out.index_add_(0, tok, h.to(out.dtype)) # out[tok[i]] += h[i] for all i
            start += cnt
        return out


class SparseMoEBlock(nn.Module):
    """[Qwen3.8] Sparse MoE FFN.

    out = sum_{e in topk} w_e * Expert_e(x) + sigmoid(x W_sg) * SharedExpert(x)
    """
    def __init__(self, d_model: int, d_ff: int, num_experts: int, top_k: int, shared_d_ff: int):
        super().__init__()
        # fail early instead of at torch.topk("selected index k out of range")
        if not 1 <= top_k <= num_experts:
            raise ValueError(
                f"MoE requires 1 <= num_experts_per_tok <= num_experts, got num_experts_per_tok={top_k}, "
                f"num_experts={num_experts}. Use num_experts=0 for a dense FFN."
            )
        self.gate = MoERouter(d_model, num_experts, top_k)
        self.experts = MoEExperts(d_model, d_ff, num_experts)
        self.shared_expert = SwiGLU(d_model, shared_d_ff)
        self.shared_expert_gate = Linear(d_model, 1)

    def forward(self, x: torch.Tensor):
        B, T, D = x.shape
        x_flat = x.reshape(-1, D) # (B, T, D) -> (N, D) where N = B*T
        router_logits, topk_weights, topk_idx = self.gate(x_flat)   # (N, E), (N, k), (N, k)
        out = self.experts(x_flat, topk_idx, topk_weights)  # (N, D)
        out = out + torch.sigmoid(self.shared_expert_gate(x_flat)) * self.shared_expert(x_flat)
        return out.reshape(B, T, D), router_logits # (B, T, D), (N, E)


def load_balancing_loss(router_logits_list: list[torch.Tensor], num_experts: int, top_k: int) -> torch.Tensor:
    """[Qwen3.8] MoE load-balancing aux loss, as in transformers load_balancing_loss_func.

    loss = E * sum_e f_e * P_e, accumulated over all MoE layers
      f_e = fraction of tokens routed to expert e, P_e = mean routing probability of expert e.
    """
    tokens_per_expert = 0.0
    router_prob = 0.0
    total_rows = 0
    for logits in router_logits_list:  # logits: (N, E) per layer
        probs = softmax(logits.float(), dim=-1)
        _, selected = torch.topk(probs, top_k, dim=-1)
        tokens_per_expert = tokens_per_expert + torch.bincount(selected.reshape(-1), minlength=num_experts).float()
        router_prob = router_prob + probs.sum(dim=0)
        total_rows += probs.shape[0]
    tokens_per_expert = tokens_per_expert / total_rows
    router_prob = router_prob / total_rows
    return num_experts * torch.sum(tokens_per_expert * router_prob)


class DecoderLayer(nn.Module):
    """[Qwen3.8] Decoder layer. Pre-norm residual, with:

    - token mixer chosen by layer_type: 'linear_attention' -> GatedDeltaNet, 'full_attention' -> GatedAttention
    - ZeroCenteredRMSNorm
    - FFN: dense SwiGLU or SparseMoEBlock
    """
    def __init__(self, layer_type: str, d_model: int, n_head: int, n_kv_head: int, head_dim: int, d_ff: int,
                 linear_num_key_heads: int, linear_num_value_heads: int, linear_key_head_dim: int, linear_value_head_dim: int,
                 linear_conv_kernel_dim: int = 4, num_experts: int = 0, num_experts_per_tok: int = 0,
                 moe_d_ff: int = 0, shared_expert_d_ff: int = 0, eps: float = 1e-6):
        super().__init__()
        assert layer_type in ("linear_attention", "full_attention")
        self.layer_type = layer_type
        self.input_layernorm = ZeroCenteredRMSNorm(d_model, eps=eps)
        if layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(d_model, linear_num_key_heads, linear_num_value_heads,
                                             linear_key_head_dim, linear_value_head_dim, linear_conv_kernel_dim, eps=eps)
        else:
            self.self_attn = GatedAttention(d_model, n_head, n_kv_head, head_dim, eps=eps)
        self.post_attention_layernorm = ZeroCenteredRMSNorm(d_model, eps=eps)
        self.is_moe = num_experts > 0
        if self.is_moe:
            self.mlp = SparseMoEBlock(d_model, moe_d_ff, num_experts, num_experts_per_tok, shared_expert_d_ff)
        else:
            self.mlp = SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        """returns (x, router_logits or None)"""
        h = self.input_layernorm(x)
        if self.layer_type == "linear_attention":
            h = self.linear_attn(h)   # no position encoding needed: conv + recurrence already carry order
        else:
            h = self.self_attn(h, cos, sin)
        x = x + h

        h = self.post_attention_layernorm(x)
        router_logits = None
        if self.is_moe:
            h, router_logits = self.mlp(h)
        else:
            h = self.mlp(h)
        x = x + h
        return x, router_logits


class MTPModule(nn.Module):
    """[Qwen3.8] Multi-Token Prediction module (mtp_num_hidden_layers = 1).

    At position t, fuse the trunk hidden state h_t with the embedding of the next token, E(x_{t+1}), to predict x_{t+2}:
        h' = fc( concat[ RMSNorm_e(E(x_{t+1})), RMSNorm_h(h_t) ] )     (2D -> D)
        h' = DecoderLayer(h')
        h' = RMSNorm(h') -> shared lm_head -> logits(x_{t+2})
    Embedding and lm_head are shared with the main model. Training signal only; not used for speculative decoding here.
    """
    def __init__(self, d_model: int, eps: float = 1e-6, **layer_kwargs):
        super().__init__()
        self.pre_fc_norm_embedding = ZeroCenteredRMSNorm(d_model, eps=eps)
        self.pre_fc_norm_hidden = ZeroCenteredRMSNorm(d_model, eps=eps)
        self.fc = Linear(2 * d_model, d_model)
        self.layer = DecoderLayer("full_attention", d_model, eps=eps, **layer_kwargs)
        self.norm = ZeroCenteredRMSNorm(d_model, eps=eps)

    def forward(self, hidden: torch.Tensor, next_token_embeds: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        h = torch.cat([self.pre_fc_norm_embedding(next_token_embeds), self.pre_fc_norm_hidden(hidden)], dim=-1)
        h = self.fc(h)
        h, router_logits = self.layer(h, cos, sin)
        return self.norm(h), router_logits


class Transformer(nn.Module):
    """[Qwen3.8] Text decoder.

    - layer i (0-indexed) is full attention iff (i+1) % full_attention_interval == 0, Gated DeltaNet otherwise
    - num_experts = 0 -> dense FFN; num_experts >= 2 -> sparse MoE
      (num_experts = 1 runs but is degenerate: see SparseMoEBlock)
    - requires 1 <= num_experts_per_tok <= num_experts when num_experts > 0
    - mtp_num_layers = 1 -> MTP logits computed during training
    - lm_head and embedding are untied

    forward(x) returns trunk logits (B, T, V); forward(x, return_aux=True) returns
    (logits, mtp_logits_list, aux_loss).
    """
    def __init__(self, d_model: int, n_head: int, d_ff: int, theta: float, vocab_size: int, context_length: int, num_layers: int,
                 n_kv_head: int = 2,
                 head_dim: int | None = None,
                 partial_rotary_factor: float = 0.25,
                 full_attention_interval: int = 4,
                 linear_num_key_heads: int = 4,
                 linear_num_value_heads: int = 8,
                 linear_key_head_dim: int = 64,
                 linear_value_head_dim: int = 64,
                 linear_conv_kernel_dim: int = 4,
                 num_experts: int = 0,
                 num_experts_per_tok: int = 2,
                 moe_d_ff: int = 256,
                 shared_expert_d_ff: int = 256,
                 mtp_num_layers: int = 1,
                 rms_norm_eps: float = 1e-6):
        super().__init__()
        head_dim = head_dim or d_model // n_head
        self.context_length = context_length
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.layer_types = [
            "full_attention" if (i + 1) % full_attention_interval == 0 else "linear_attention"
            for i in range(num_layers)
        ]

        layer_kwargs = dict(
            n_head=n_head, n_kv_head=n_kv_head, head_dim=head_dim, d_ff=d_ff,
            linear_num_key_heads=linear_num_key_heads, linear_num_value_heads=linear_num_value_heads,
            linear_key_head_dim=linear_key_head_dim, linear_value_head_dim=linear_value_head_dim,
            linear_conv_kernel_dim=linear_conv_kernel_dim, num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok, moe_d_ff=moe_d_ff, shared_expert_d_ff=shared_expert_d_ff,
        )

        self.embedding = Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            DecoderLayer(layer_type, d_model, eps=rms_norm_eps, **layer_kwargs) for layer_type in self.layer_types
        ])
        self.norm = ZeroCenteredRMSNorm(d_model, eps=rms_norm_eps)
        self.lm_head = Linear(d_model, vocab_size)
        self.rotary_emb = PartialRoPE(head_dim, theta=theta, partial_rotary_factor=partial_rotary_factor) # shared across layers; no rotation happens here
        self.mtp_layers = nn.ModuleList([
            MTPModule(d_model, eps=rms_norm_eps, **layer_kwargs) for _ in range(mtp_num_layers)
        ])

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None, return_aux: bool = False):
        B, T = x.shape
        assert T <= self.context_length, f"Cannot forward sequence of length {T}, context length is only {self.context_length}"

        if token_positions is None:
            token_positions = torch.arange(T, device=x.device)
        cos, sin = self.rotary_emb(token_positions, device=x.device, dtype=self.embedding.weight.dtype)
        # cos, sin: (T, rotary_dim)

        h = self.embedding(x)   # (B, T, D)
        router_logits_list = []
        for layer in self.layers:
            h, router_logits = layer(h, cos, sin)
            if router_logits is not None:
                router_logits_list.append(router_logits) # (Layers, N, E)
        h = self.norm(h)
        logits = self.lm_head(h)

        if not return_aux:
            return logits

        # MTP module k at position t uses (h_t from the previous depth, E(x_{t+k})) to predict x_{t+k+1};
        # for shifted targets y, the logits of length T-k align with labels y[:, k:]
        mtp_logits = []
        h_prev = h
        for k, mtp in enumerate(self.mtp_layers, start=1):
            L = T - k
            if L <= 0:
                break
            cos_k, sin_k = (cos[:L], sin[:L]) if cos.ndim == 2 else (cos[:, :L], sin[:, :L])
            h_prev, _ = mtp(h_prev[:, :L], self.embedding(x[:, k:k + L]), cos_k, sin_k)
            mtp_logits.append(self.lm_head(h_prev))

        if router_logits_list:
            aux_loss = load_balancing_loss(router_logits_list, self.num_experts, self.num_experts_per_tok)
        else:
            aux_loss = logits.new_zeros(())
        return logits, mtp_logits, aux_loss
