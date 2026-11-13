"""Train a Qwen3.8-style language model on user-provided data.

Changes for Qwen3.8 are marked with `[Qwen3.8]`. Total loss:
    loss = CE(main) + mtp_loss_weight * mean_k CE(MTP_k) + router_aux_loss_coef * load_balancing_loss (MoE only)
"""

import os
import time
import math
import argparse
import torch
import numpy as np
import csv
# [Qwen3.8] wandb is imported lazily under --use_wandb, so a local env without it still runs

from tokenizer_optimized import Tokenizer
# -> To use tiktoken instead, make sure the vocab size matches (50257 for GPT2) and adapt `generate`

from train_model import (
    cross_entropy, AdamW, lr_cosine_schedule, 
    gradient_clipping, get_batch, save_checkpoint, load_checkpoint,
    get_param_groups,  # [Qwen3.8]
)

from model import Transformer as Model
from model import softmax

device = "cpu"
if torch.cuda.is_available():
    device = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available(): # macOS M-series GPU
    device = "mps"
print(f"using device: {device}")

def parse_args():
    parser = argparse.ArgumentParser(description="Train a model on user-provided data")
    
    # data and output paths
    parser.add_argument('--train_data', type=str, required=True, help='Path to train.bin (np.memmap)')
    parser.add_argument('--val_data', type=str, required=True, help='Path to val.bin (np.memmap)')
    parser.add_argument('--tokenizer_vocab', type=str, required=True, help='Path to tokenizer vocab file (json)')
    parser.add_argument('--tokenizer_merges', type=str, required=True, help='Path to tokenizer merges file (txt)')
    parser.add_argument('--out_dir', type=str, default='out', help='Directory to save checkpoints')
    
    # training hyperparameters
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
    parser.add_argument('--max_iters', type=int, default=5000, help='Total number of training iterations')
    parser.add_argument('--eval_interval', type=int, default=500, help='Evaluate the model every eval_interval steps')
    parser.add_argument('--eval_iters', type=int, default=200, help='Number of iters in ONE evaluation run')
    parser.add_argument('--log_interval', type=int, default=10, help='Every log_interval steps, log the training loss')

    # model hyperparameters
    parser.add_argument('--vocab_size', type=int, required=True, help='Size of models vocabulary, must align with tokenizer vocab size')
    parser.add_argument('--context_length', type=int, default=256, help='Context length for the model')
    parser.add_argument('--n_head', type=int, default=8, help='Number of attention (query) heads in full-attention layers')
    # [Qwen3.8] official rope_theta = 1e7 (was 1e4)
    parser.add_argument('--theta', type=float, default=10_000_000, help='Theta parameter for RoPE')
    # [Qwen3.8] 8 layers = 2 x [GDN, GDN, GDN, Attn], so the last layer is full attention (was 6)
    parser.add_argument('--n_layers', type=int, default=8, help='Number of transformer layers')
    parser.add_argument('--d_model', type=int, default=512, help='Dimensionality of the model wrt embd space')
    parser.add_argument('--d_ff', type=int, default=1344, help='Dimensionality of the dense feedforward layer (ignored when --num_experts > 0)')

    # [Qwen3.8] Qwen3.8 architecture hyperparameters; defaults are the official shapes scaled down to TinyStories size.
    # Gated Attention (full attention layers)
    parser.add_argument('--n_kv_head', type=int, default=2, help='[Qwen3.8] Number of KV heads (GQA)')
    parser.add_argument('--head_dim', type=int, default=64, help='[Qwen3.8] Head dim of full-attention layers (official: 256)')
    parser.add_argument('--partial_rotary_factor', type=float, default=0.25, help='[Qwen3.8] Fraction of head_dim that gets RoPE')
    parser.add_argument('--full_attention_interval', type=int, default=4, help='[Qwen3.8] Every N-th layer is full attention, others are Gated DeltaNet')
    # Gated DeltaNet (linear attention layers)
    parser.add_argument('--linear_num_key_heads', type=int, default=4, help='[Qwen3.8] Gated DeltaNet key/query heads (official: 16)')
    parser.add_argument('--linear_num_value_heads', type=int, default=8, help='[Qwen3.8] Gated DeltaNet value heads (official: 32 for 35B-A3B, 48 for 27B)')
    parser.add_argument('--linear_key_head_dim', type=int, default=64, help='[Qwen3.8] Gated DeltaNet key head dim (official: 128)')
    parser.add_argument('--linear_value_head_dim', type=int, default=64, help='[Qwen3.8] Gated DeltaNet value head dim (official: 128)')
    parser.add_argument('--linear_conv_kernel_dim', type=int, default=4, help='[Qwen3.8] Causal depthwise conv kernel size')
    # MoE (0 = dense FFN; >0 = sparse MoE)
    parser.add_argument('--num_experts', type=int, default=0,
                        help='[Qwen3.8] Number of routed experts; 0 = dense FFN, >= 2 = sparse MoE (1 is degenerate: router is a no-op). Official MoE: 256')
    parser.add_argument('--num_experts_per_tok', type=int, default=2,
                        help='[Qwen3.8] Top-k routed experts per token, must satisfy 1 <= k <= num_experts when MoE is on (official: 8)')
    parser.add_argument('--moe_d_ff', type=int, default=256, help='[Qwen3.8] Hidden dim of each routed expert (official: 512 at d_model 2048)')
    parser.add_argument('--shared_expert_d_ff', type=int, default=256, help='[Qwen3.8] Hidden dim of the shared expert (official: 512)')
    parser.add_argument('--router_aux_loss_coef', type=float, default=1e-3, help='[Qwen3.8] Load-balancing loss coefficient (official: 0.001)')
    # MTP
    parser.add_argument('--mtp_num_layers', type=int, default=1, help='[Qwen3.8] Number of MTP modules (official: 1); 0 disables MTP')
    parser.add_argument('--mtp_loss_weight', type=float, default=0.3,
                        help='[Qwen3.8] Weight of the MTP loss. Not published by Qwen; 0.3 follows DeepSeek-V3')
    
    # Optimizer hyperparameters
    parser.add_argument('--weight_decay', type=float, default=1e-1)
    parser.add_argument('--max_norm', type=float, default=1.0, help='Gradient clipping norm')
    # [Qwen3.8] AdamW betas/eps configurable; defaults are Qwen's published values, beta=(0.9, 0.95), eps=1e-8
    parser.add_argument('--beta1', type=float, default=0.9)
    parser.add_argument('--beta2', type=float, default=0.95)
    parser.add_argument('--adam_eps', type=float, default=1e-8)
    
    # Learning rate schedule parameters
    parser.add_argument('--max_lr', type=float, default=6e-4)
    parser.add_argument('--min_lr', type=float, default=6e-5)
    parser.add_argument('--warmup_iters', type=int, default=500)
    parser.add_argument('--lr_decay_iters', type=int, default=5000)
    
    # Logging
    #parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--use_wandb', action='store_true', help='Use Weights and Biases for logging')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')

    return parser.parse_args()

tokenizer = None  # [Qwen3.8] bugfix: was undefined, so `if tokenizer is None` in main() raised NameError

def init_tokenizer(vocab_file, merge_file, special_tokens=["<|endoftext|>"]):
    global tokenizer
    tokenizer = Tokenizer.from_files(vocab_file, merge_file, special_tokens)

@torch.no_grad()
def estimate_loss(model, data, batch_size, context_length, device, eval_iters):
    model.eval()
    losses = torch.zeros(eval_iters)
    for k in range(eval_iters):
        X, Y = get_batch(data, batch_size, context_length, device) # (B, T)
        logits = model(X) # (B, T, V)
        loss = cross_entropy(logits.view(-1, logits.size(-1)), Y.view(-1)) # (B*T, V), (B*T,)
        losses[k] = loss.item()
    model.train()
    return losses.mean()

@torch.no_grad()
def generate(model, tokenizer, context, max_new_tokens, temperature=1.0, top_p=0.9, eos_id=None, context_length=256, device=None):
    """
    context: prompt string
    temperature: 1.0 = no effect
    top_p: nucleus sampling threshold
    """
    model.eval()

    idx = torch.tensor(tokenizer.encode(context), dtype=torch.long, device=device).unsqueeze(0) # (1, T)
    generated_tokens = []

    for _ in range(max_new_tokens):
        idx_cond = idx if idx.size(1) <= context_length else idx[:, -context_length:]

        logits = model(idx_cond)
        logits = logits[:, -1, :] # (1, V)

        logits = logits / max(temperature, 1e-5)

        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            cumulative_probs = torch.cumsum(softmax(sorted_logits, dim=-1), dim=-1)

            # shift right so the token that crosses top_p is kept, and always keep the first one
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0

            for b in range(logits.size(0)):
                indices_to_remove = sorted_indices[b][sorted_indices_to_remove[b]]
                logits[b, indices_to_remove] = -float('Inf')

        probs = softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
        generated_tokens.append(idx_next.item())

        idx = torch.cat((idx, idx_next), dim=1)

        if eos_id is not None and (idx_next.item() == eos_id):
            break

    return tokenizer.decode(idx[0].tolist()), tokenizer.decode(generated_tokens)
    # (full_sequence, newly_generated)

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # Record training configurations at the begining of the log
    print("="*20 + " Training Configurations " + "="*20)
    for arg in vars(args):
        print(f"{arg:20}: {getattr(args, arg)}")
    print("="*65)

    metrics_path = os.path.join(args.out_dir, "metrics.csv")
    with open(metrics_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["iter", "train_loss", "val_loss", "lr"])

    if tokenizer is None:
        init_tokenizer(args.tokenizer_vocab, args.tokenizer_merges)

    # use np.memmap to load data in a memory-efficient way
    train_data = np.memmap(args.train_data, dtype=np.uint16, mode='r')
    val_data = np.memmap(args.val_data, dtype=np.uint16, mode='r')

    # model, optimizer
    # [Qwen3.8] Qwen3.8 architecture hyperparameters
    model = Model(
        d_model=args.d_model, n_head=args.n_head, d_ff=args.d_ff, theta=args.theta, vocab_size=args.vocab_size,
        context_length=args.context_length, num_layers=args.n_layers,
        n_kv_head=args.n_kv_head, head_dim=args.head_dim, partial_rotary_factor=args.partial_rotary_factor,
        full_attention_interval=args.full_attention_interval,
        linear_num_key_heads=args.linear_num_key_heads, linear_num_value_heads=args.linear_num_value_heads,
        linear_key_head_dim=args.linear_key_head_dim, linear_value_head_dim=args.linear_value_head_dim,
        linear_conv_kernel_dim=args.linear_conv_kernel_dim,
        num_experts=args.num_experts, num_experts_per_tok=args.num_experts_per_tok,
        moe_d_ff=args.moe_d_ff, shared_expert_d_ff=args.shared_expert_d_ff,
        mtp_num_layers=args.mtp_num_layers,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_mtp = sum(p.numel() for p in model.mtp_layers.parameters())
    print(f"[Qwen3.8] layer_types: {model.layer_types}")
    print(f"[Qwen3.8] params: {n_params/1e6:.2f}M total ({n_mtp/1e6:.2f}M in MTP module)")

    # [Qwen3.8] weight decay only on selected param groups (zero-centered norms decay; A_log/dt_bias/GatedRMSNorm do not)
    optimizer = AdamW(get_param_groups(model, args.weight_decay), lr=args.max_lr,
                      betas=(args.beta1, args.beta2), eps=args.adam_eps) # lr here is a placeholder, overwritten by the cosine schedule

    # checkpoint recovery
    start_iter = 0
    if args.resume:
        start_iter = load_checkpoint(args.resume, model, optimizer)
        print(f"Resuming from iteration {start_iter}")

    # initialize wandb
    if args.use_wandb:
        import wandb  # [Qwen3.8] lazy import
        wandb.init(project="training-260114-orig", config=args)

    # TRAIN LOOP
    X, Y = get_batch(train_data, args.batch_size, args.context_length, device) # initial batch
    t0 = time.time()

    for it in range(start_iter, args.max_iters):
        
        # update learning rate (Cosine Schedule)
        lr = lr_cosine_schedule(it, args.max_lr, args.min_lr, args.warmup_iters, args.lr_decay_iters)
        for param_group in optimizer.param_groups: 
            param_group['lr'] = lr

        # once in a while (eval interval) eval and log
        last_step = (it == args.max_iters - 1)
        if (it % args.eval_interval == 0) or last_step:
            train_loss = estimate_loss(model, train_data, args.batch_size, args.context_length, device, args.eval_iters)
            val_loss = estimate_loss(model, val_data, args.batch_size, args.context_length, device, args.eval_iters)
            print(f"Iter {it}: train loss {train_loss:.4f}, val loss {val_loss:.4f}, lr {lr:.2e}")
            
            if args.use_wandb:
                import wandb  # [Qwen3.8] lazy import
                wandb.log({
                    "iter": it,
                    "train/loss": train_loss,
                    "val/loss": val_loss,
                    "lr": lr,
                })
        
            with open(metrics_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([it, train_loss.item() if torch.is_tensor(train_loss) else train_loss, 
                         val_loss.item() if torch.is_tensor(val_loss) else val_loss, 
                         lr])

            # generate from model (every eval interval)
            context, temperature, top_p = "Once upon a time, ", 1.0, 0.9
            full_sentence, new_tokens = generate(
                model, 
                tokenizer=tokenizer,
                context=context, 
                max_new_tokens=100, 
                temperature=temperature, 
                top_p=top_p, 
                eos_id=tokenizer.special_token_to_id.get("<|endoftext|>"),
                context_length=args.context_length,
                device=device
            )
            print(f"[Generated at iter {it}, temperature {temperature}, top_p {top_p}]: {full_sentence}")

        # once in a while (checkpoint interval) save the model
        if (it % (args.eval_interval * 10) == 0 and it > 0) or last_step:
            ckpt_path = os.path.join(args.out_dir, f"ckpt_iter_{it}.pt")
            save_checkpoint(model, optimizer, it, ckpt_path)
        
        # --------------------------------------------
        # Train for one step
        # [Qwen3.8] main next-token loss + MTP loss + MoE load-balancing loss
        logits, mtp_logits, aux_loss = model(X, return_aux=True)
        main_loss = cross_entropy(logits.reshape(-1, logits.size(-1)), Y.reshape(-1))
        loss = main_loss
        mtp_loss = None
        if len(mtp_logits) > 0:
            # MTP module k produces T-k logits, which align with Y[:, k:]
            mtp_losses = [
                cross_entropy(ml.reshape(-1, ml.size(-1)), Y[:, k:].reshape(-1))
                for k, ml in enumerate(mtp_logits, start=1)
            ]
            mtp_loss = torch.stack(mtp_losses).mean()
            loss = loss + args.mtp_loss_weight * mtp_loss
        if args.num_experts > 0:
            loss = loss + args.router_aux_loss_coef * aux_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward() 
        grad_norm = gradient_clipping(model.parameters(), args.max_norm) 
        optimizer.step() 
        # --------------------------------------------

        # next batch
        X, Y = get_batch(train_data, args.batch_size, args.context_length, device)

        if it % args.log_interval == 0:
            t1 = time.time()
            dt = t1 - t0
            t0 = t1
            # [Qwen3.8] print the split losses (loss is the weighted sum)
            msg = f"iter {it}: loss {loss.item():.4f}, main {main_loss.item():.4f}"
            if mtp_loss is not None:
                msg += f", mtp {mtp_loss.item():.4f}"
            if args.num_experts > 0:
                msg += f", aux {aux_loss.item():.4f}"
            print(msg + f", time {dt*1000:.2f}ms, grad_norm {grad_norm:.4f}")

    # final save - no need. Because the last step in the loop already does it
    # save_checkpoint(model, optimizer, args.max_iters, os.path.join(args.out_dir, "final_model.pt"))

if __name__ == "__main__":
    main()