import torch
import numpy as np
import math
import os
from typing import Optional, Callable, Iterable, BinaryIO, IO

def cross_entropy(o_i, y_i):
    """
    o_i: logits, (batch_like, vocab_size)
    y_i: targets, (batch_like,)
    returns: scalar mean loss
    """
    o_i = o_i - o_i.max(dim=-1, keepdim=True).values # keepdim, otherwise broadcast goes wrong

    o_y = o_i.gather(dim=-1, index=y_i.unsqueeze(-1)).squeeze(-1) # (batch_like,) == o_i[arange(n), y_i]
    logsumexp = torch.log(torch.exp(o_i).sum(dim=-1))

    ce = -o_y + logsumexp    # (batch_like,)
    ce = ce.mean()           # scalar
    return ce

class AdamW(torch.optim.AdamW):
    # [Qwen3.8] betas (0.9, 0.95), eps 1e-8, weight_decay 0.1 + warmup + cosine to 10% of peak,
    # matching Qwen's published pretraining recipe. Where weight decay is applied is Qwen-specific;
    # see get_param_groups.
    def __init__(self, params, lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0):
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)

    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            alpha = group['lr']
            beta1, beta2 = group['betas']
            eps = group['eps']
            lambda_ = group['weight_decay']

            for theta in group['params']:
                if theta.grad is None:
                    continue

                grad = theta.grad.data
                state = self.state[theta]

                if len(state) == 0:
                    state['step'] = 0
                    state['m'] = torch.zeros_like(theta.data)
                    state['v'] = torch.zeros_like(theta.data)

                m, v = state['m'], state['v']
                state['step'] += 1 # begins at 1
                t = state['step']

                # m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
                m.mul_(beta1).add_(grad, alpha=1 - beta1)
                # v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                bias_correction1 = 1 - beta1 ** t
                bias_correction2 = 1 - beta2 ** t
                alpha_t = alpha * math.sqrt(bias_correction2) / bias_correction1

                denom = v.sqrt().add_(eps)
                theta.addcdiv_(m, denom, value=-alpha_t)

                # decoupled weight decay
                if lambda_ != 0:
                    theta.mul_(1 - alpha * lambda_)
                    # same as theta = theta - alpha * lambda_ * theta, without the extra tensor

        return loss

# [Qwen3.8] parameter-name suffixes excluded from weight decay
NO_WEIGHT_DECAY_SUFFIXES = (
    "A_log",              # Gated DeltaNet decay rate
    "dt_bias",            # Gated DeltaNet time-step bias
    "gated_norm.weight",  # GatedRMSNorm, gain centered at 1, decay would pull it to 0
)

def get_param_groups(model: torch.nn.Module, weight_decay: float):
    """[Qwen3.8] AdamW parameter groups.

    ZeroCenteredRMSNorm has gain = 1 + w with w centered at 0, so weight decay pulls the gain back to 1:
    that makes decaying norm weights safe. Everything gets weight decay except A_log, dt_bias and the
    (non-zero-centered) GatedRMSNorm weight.
    """
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if name.endswith(NO_WEIGHT_DECAY_SUFFIXES) else decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]

def lr_cosine_schedule(t, alpha_max, alpha_min, T_w, T_c):
    """
    t: current step
    alpha_max: peak learning rate
    alpha_min: final learning rate
    T_w: warmup steps
    T_c: cosine annealing steps
    """
    if t < T_w:
        alpha_t = alpha_max * t / T_w
    elif t >= T_w and t <= T_c:
        temp = math.pi * (t-T_w) / (T_c-T_w)
        alpha_t = alpha_min + 1/2 * (1 + math.cos(temp)) * (alpha_max - alpha_min)
    elif t > T_c:
        alpha_t = alpha_min

    return alpha_t

def gradient_clipping(params: Iterable[torch.nn.Parameter], max_norm: float, eps: float=1e-6):
    # [Qwen3.8] bugfix: a generator gets exhausted by the norm pass, so the scaling loop never ran
    # and clipping was a no-op. Materialize it first.
    params = list(params)
    grads = [p.grad.detach().flatten() for p in params if p.grad is not None]
    if len(grads) == 0:
        return

    g = torch.cat(grads)

    g_norm = torch.linalg.norm(g)

    if g_norm >= max_norm:
        clip_coef = max_norm / (g_norm + eps)
        for p in params:
            if p.grad is not None:
                p.grad.detach().mul_(clip_coef)

    return g_norm # returned for monitoring

def get_batch(data, batch_size, context_length, device):
    """
    data: the input sequence, (context_length,)
    returns:
        x: (batch_size, context_length)
        y: (batch_size, context_length)
    """

    ix = torch.randint(0, len(data) - context_length, (batch_size,))

    # slicing keeps np.memmap lazy: only the touched pages are read from disk
    x_list = [data[i : i + context_length].astype(np.int64) for i in ix]
    y_list = [data[i + 1 : i + context_length + 1].astype(np.int64) for i in ix]

    # stack only after slicing so the memmap stays lazy
    x = torch.from_numpy(np.stack(x_list)).to(device) # or torch.tensor(data)
    y = torch.from_numpy(np.stack(y_list)).to(device)

    return x.to(device), y.to(device)


def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer, iteration: int,
                    out: str | os.PathLike | BinaryIO | IO[bytes]):
    """Dump model, optimizer and iteration to the file-like object out.
    """

    obj = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'iteration': iteration,
    }
    torch.save(obj, out)
    
def load_checkpoint(src: str | os.PathLike | BinaryIO | IO[bytes], 
                    model: torch.nn.Module, optimizer: torch.optim.Optimizer):
    obj = torch.load(src, map_location="cpu")  # [Qwen3.8] load to CPU first so cross-device (cuda/mps/cpu) resume works
    model.load_state_dict(obj['model'])
    optimizer.load_state_dict(obj['optimizer'])
    return obj['iteration']