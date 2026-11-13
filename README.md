# qwen38-from-scratch

A from-scratch, tensor-level reimplementation of the Qwen3.8 text decoder, plus a small-scale pretraining run on TinyStories.

No `nn.Linear`, `nn.LayerNorm`, `nn.Conv1d`, or `nn.Transformer`. Every layer is written out of raw tensor operations.

The point is not to re-train a frontier model. It is to make the architecture legible: to see exactly how each tensor is shaped and transformed at every step, and to have the thing actually train.

## Architecture

Qwen3.0 was a clean, conventional dense transformer: SwiGLU instead of GELU MLP, RoPE instead of learned positions, pre-norm RMSNorm instead of post-norm LayerNorm. Qwen3.8 keeps that skeleton and engineers almost every part of it:

| Component | Qwen3.0 (previous work) | Qwen3.8 (this repo) |
|---|---|---|
| Token mixer | softmax full attention in every layer | 3× Gated DeltaNet (linear attention) + 1× Gated Attention per 4 layers |
| Attention heads | MHA, `head_dim = d_model / n_head` | GQA, `head_dim` decoupled from `d_model` |
| Attention output | straight into `o_proj` | `sigmoid(gate) * attn` before `o_proj` |
| Q/K | no normalization | QK-Norm |
| Positional encoding | RoPE on all dims, adjacent pairs, θ=1e4 | Partial RoPE on 25% of dims, `rotate_half`, θ=1e7 |
| Norm | RMSNorm, gain init 1 | Zero-centered RMSNorm, `w` init 0, weight-decayed |
| FFN | dense SwiGLU | dense SwiGLU **or** sparse MoE + shared expert |
| Training objective | next-token | next-token + MTP + MoE load-balancing loss |
| Init | Xavier-style | `normal(0, 0.02)`, embedding and `lm_head` untied |

Both the dense and MoE variants are supported from the same code — switch with `--num_experts`.

### Highlights

- **Gated DeltaNet** (`main/model.py`). Linear attention with a delta-rule state update, parallelized over sequence length via chunked WY/UT representation. A per-token recurrent reference implementation (`recurrent_gated_delta_rule`) is kept alongside the chunked one (`chunk_gated_delta_rule`) for testing. Decay `g` is computed Mamba-style with a numerically stable softplus.
- **Block inverse of a unit lower-triangular matrix** (`invert_unit_lower_triangular`). Chunked delta rule needs `(I + A)^{-1}`. `torch.linalg.solve_triangular` was measurably pathological on Apple MPS — one kernel launch per matrix in the batch, so ~1024 tiny launches per forward. This implementation solves it with pure batched matmuls using the 2×2 block-inverse identity, recursing from 64 1×1 inverses up in `log2(64) = 6` rounds. Exact (fp32 max error ~3e-6), and roughly an order of magnitude faster than the reference path once the batch is large.
- **Gated Attention**. Sigmoid output gate after SDPA; the head can switch itself off, which suppresses attention sinks and massive activations.
- **Zero-centered RMSNorm**. `out = norm(x) * (1 + w)` with `w` initialized to 0, so weight decay pulls the effective gain toward 1 (neutral) instead of toward 0 (dead channel). `A_log`, `dt_bias`, and the gated norm's weight are excluded from weight decay.
- **Sparse MoE**. 256 experts, top-8 routing, plus one always-on shared expert, with the standard auxiliary load-balancing loss (coefficient 1e-3). The expert loop is a plain Python loop — correct but slow; it is there to be readable, not to be fast.
- **MTP**. One module predicting the token after next, providing an additional training signal.

## Verification

`main/verify_model.py` runs deterministic numerical checks against Hugging Face's reference implementation using tiny random weights — no downloads, no pretrained checkpoints:

```
[PASS] Block inverse vs triangular solve     max_abs=1.431e-06
[PASS] Block inverse gradients (lower part)  max_abs=1.192e-06
[PASS] Delta outputs / T=1,63,64,65,129      max_abs=1.788e-07
[PASS] Delta gradients / q,k,v,g,beta        max_abs=2.049e-07
[PASS] Dense logits vs HF Qwen3Next          max_abs=4.061e-07
[PASS] MoE logits vs HF Qwen3Next            max_abs=5.439e-07
[PASS] Dense + MTP + AdamW resume            max_abs=0.000e+00
[PASS] MoE + MTP + AdamW resume              max_abs=0.000e+00

8/8 checks passed | 1.36s
```

Three things are covered: the math itself (chunked kernels vs. per-token references, forward and backward), inference (same config, converted weights, all logits vs. HF), and training (real backward + AdamW, then checkpoint resume compared against an uninterrupted run).

```bash
python main/verify_model.py            # all checks
python main/verify_model.py --skip-hf  # local checks only, no transformers needed
```

## Quick start

### Data

Tokenized data goes in `tokenized_data/`, as `uint16` memmap files:

- `train.bin`, `val.bin` — raw token ids, no header
- `trained_tokenizer/vocab_*.json`, `trained_tokenizer/merges_*.json` — BPE vocabulary and merges

Neither the `.bin` files nor the tokenizer JSONs are in this repo (too large). The tokenizer was trained from scratch in [bpe-optimized-from-scratch](https://github.com/Siyuan-Harry/bpe-optimized-from-scratch).

### Train

Dense:

```bash
python main/run_training.py \
  --train_data tokenized_data/TinyStoriesV2-GPT4-train.bin \
  --val_data   tokenized_data/TinyStoriesV2-GPT4-valid.bin \
  --tokenizer_vocab  trained_tokenizer/vocab_tinystories_optimized.json \
  --tokenizer_merges trained_tokenizer/merges_tinystories_optimized.json \
  --vocab_size 10000 \
  --out_dir out/dense
```

MoE, same architecture except the FFN:

```bash
python main/run_training.py ... --num_experts 8 --out_dir out/moe
```

`--vocab_size` must match the tokenizer. Checkpoints and `metrics.csv` land in `--out_dir` as `ckpt_iter_<N>.pt`.

Useful flags: `--n_layers`, `--d_model`, `--context_length`, `--n_kv_head`, `--head_dim`, `--full_attention_interval`, `--linear_num_key_heads`, `--linear_num_value_heads`, `--num_experts_per_tok`, `--mtp_num_layers 0` to disable MTP, `--resume`, `--use_wandb`.

Device is picked automatically: CUDA → MPS → CPU.

## Layout

```
main/
  model.py                # the architecture: all layers written from tensor ops
  train_model.py          # cross-entropy, AdamW, LR schedule, clipping, batching, checkpoints
  run_training.py         # CLI entry point, training loop, sampling
  tokenizer_optimized.py  # byte-level BPE
tokenized_data/           # train.bin / val.bin (not committed)
trained_tokenizer/        # vocab / merges JSON (not committed)
```

## Not implemented

| Missing | Why |
|---|---|
| Vision encoder / multimodal mRoPE | Text-only pretraining; for pure text, mRoPE degenerates to 1D RoPE. |
| Inference cache (KV cache for full attention; conv + recurrent state for Gated DeltaNet) | `generate` recomputes the whole sequence per token, same as before. The recurrent delta rule is already there; only cache management is missing. |
| MTP speculative decoding | MTP is used as a training signal only. |
| Fused kernels (FLA Triton delta rule, causal-conv1d CUDA) | MPS can't run Triton or CUDA. The matmul-based block inverse is the substitute. |
| Efficient MoE (expert parallelism, grouped GEMM, global-batch load balancing) | Distributed-training infrastructure. |
| Mixed precision, 262K context, post-training (SFT/RL/thinking mode) | Outside the scope of "reproduce the architecture and pretrain at small scale." |
