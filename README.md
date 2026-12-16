# llm-fundamentals

A structured study log combining **from-scratch implementation labs** (Jupyter notebooks in `labs/`) with **companion concept notes** (standalone HTML pages in `notes/`).

> **Authorship & Transparency:** Core algorithm implementations inside each lab are hand-coded from scratch to verify the math and build intuition. Concept notes, lab self-check assertions, visualization helpers, and diagrams are AI-assisted and explicitly labeled per cell/page.

---

## Implementation Labs

Machine-readable metadata (stack pills, verified takeaways, bidirectional Note ↔ Lab links, and extracted hand-coded code snippets for website rendering) lives in [`labs/labs_manifest.json`](labs/labs_manifest.json).

### Lab 1: Scaled Dot-Product Causal Attention
`NumPy` · **Verifies:** [Note 1.5 — Attention](notes/1-5-attention.html) · [Note 1.3 — Softmax & Cross-Entropy](notes/1-3-softmax-and-cross-entropy.html) · [Open Notebook](labs/Lab1_Causal_Attention.ipynb)

**Verified:** Implemented single-head scaled dot-product causal attention from scratch in NumPy; verified probability row-sums (`1.0`), exact zero future weights (`k=1` mask), token-0 identity (`out[0] == V[0]`), and reference output within `1e-4`.

<details>
<summary>Preview Hand-Coded Implementation (<code>causal_attention</code>)</summary>

```python
# [Hand-Coded — Core Implementation]
import numpy as np


def causal_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray):
    """
    Q, K, V: shape (T, d)
    Returns:
      out: shape (T, d)
      weights: shape (T, T)
    """
    T, d = Q.shape

    # 1. Compute scaled dot-product scores (T, T)
    scores = (Q @ K.T) / np.sqrt(d)

    # 2. Mask future tokens (j > i) with -np.inf
    future = np.triu(np.ones((T, T), dtype=bool), k=1)
    scores = np.where(future, -np.inf, scores)

    # 3. Compute numerically safe row-wise softmax -> weights (T, T)
    e = np.exp(scores - scores.max(axis=-1, keepdims=True))
    w = e / e.sum(axis=-1, keepdims=True)

    # 4. Compute weighted sum of V -> out (T, d)
    out = w @ V

    return out, w
```

</details>

---

### Lab 2: Pre-Norm `RMSNorm` + `SwiGLU` MLP Block
`PyTorch` · **Verifies:** [Note 1.6 — The Transformer Block](notes/1-6-the-transformer-block.html) · [Note 1.7 — Activation Functions](notes/1-7-activation-functions.html) · [Note 2.2 — Normalization](notes/2-2-normalization.html) · [Open Notebook](labs/Lab2_RMSNorm_SwiGLU.ipynb)

**Verified:** Built Pre-Norm `RMSNorm` + bias-free `SwiGLU` in PyTorch; matched Note 1.6's worked `RMSNorm` example (`[3, -1, 2, 0]`) to `1e-4`, verified `576` parameters (`3 × 8 × 24`), and confirmed finite backward gradients via `sqrt(ms + eps)`.

<details>
<summary>Preview Hand-Coded Implementation (<code>rmsnorm</code>, <code>SwiGLU</code>, <code>PreNormMLPBlock</code>)</summary>

```python
# [Hand-Coded — Core Implementation]
import torch
import torch.nn as nn
import torch.nn.functional as F


def rmsnorm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    # 1. Compute root mean square along the last axis (-1) with keepdim=True
    rms = torch.sqrt(torch.pow(x, 2).mean(dim=-1, keepdim=True) + eps)

    # 2. Rescale x by its RMS
    return x / rms


class SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        # 1. Define gate (d -> hidden), up (d -> hidden), and down (hidden -> d), all bias=False
        self.w_gate = nn.Linear(d, hidden, bias=False)
        self.w_up = nn.Linear(d, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 2. Compute gated hidden activations: SiLU(w_gate(x)) * w_up(x)
        ls = F.silu(self.w_gate(x)) * self.w_up(x)

        # 3. Project back down to model dimension d
        return self.w_down(ls)


class PreNormMLPBlock(nn.Module):
    def __init__(self, d: int, hidden: int, eps: float = 1e-5):
        super().__init__()
        # 1. Save eps and initialize the SwiGLU MLP
        self.eps = eps
        self.mlp = SwiGLU(d, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 2. Pre-norm + residual connection: x + mlp(rmsnorm(x, eps))
        return x + self.mlp(rmsnorm(x, self.eps))
```

</details>

---

### Lab 3: Multi-Head Causal Attention
`PyTorch` · **Verifies:** [Note 1.5 — Attention](notes/1-5-attention.html) · [Transformer Flow & Dimensions](notes/transformer-flow-dimensions.html) · [Open Notebook](labs/Lab3_Multi_Head_Causal_Attention.ipynb)

**Verified:** Implemented fused-QKV Multi-Head Causal Attention (`F.scaled_dot_product_attention`, `is_causal=True`) in PyTorch; verified `(2, 5, 8)` shape preservation, `4d² = 256` parameters, and strict causality (`0.00` diff on `t_0..t_3` when `t_4 = 999.0`).

<details>
<summary>Preview Hand-Coded Implementation (<code>MultiHeadCausalAttention</code>)</summary>

```python
# [Hand-Coded — Core Implementation]
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadCausalAttention(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        # 1. Verify d is divisible by heads and store head count
        assert d % heads == 0, "d should be divisible by heads"
        self.h = heads

        # 2. Define bias-free fused QKV projection (d -> 3*d) and output mix (d -> d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape

        # 1. Project to fused QKV, split last axis into (3, h, d_k), and unbind into q, k, v
        q, k, v = self.qkv(x).view(B, T, 3, self.h, d // self.h).unbind(2)

        # 2. Move head axis before sequence axis: (B, T, h, d_k) -> (B, h, T, d_k)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        # 3. Run batched causal scaled dot-product attention across all heads
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        # 4. Swap axes back and merge heads: (B, h, T, d_k) -> (B, T, d)
        a = a.transpose(1, 2).reshape(B, T, d)

        # 5. Mix concatenated head outputs via W_O
        return self.wo(a)
```

</details>

---

### Lab 4: Custom `AdamW` Optimizer + WSD Learning-Rate Schedule
`PyTorch` · **Verifies:** [Note 2.1 — Adam and AdamW](notes/2-1-adam-and-adamw.html) · [Note 2.4 — Learning-Rate Schedules](notes/2-4-learning-rate-schedules.html) · [Open Notebook](labs/Lab4_Custom_AdamW_WSD_LR_Schedule.ipynb)

**Verified:** Implemented `wsd_lr` and `SimpleAdamW` from scratch in PyTorch; verified exact WSD schedule checkpoints (`t = 0, 100, 500, 900, 999`) to `1e-9` and matched `torch.optim.AdamW` parameter updates within `1e-6` over multi-step WSD training.

<details>
<summary>Preview Hand-Coded Implementation (<code>wsd_lr</code>, <code>SimpleAdamW</code>)</summary>

```python
# [Hand-Coded — Core Implementation]
import torch


def wsd_lr(step: int, peak: float, total: int, warmup: int, decay_frac: float = 0.2) -> float:
    # 1. Compute exact integer start of the final linear decay phase
    decay_start = total - int(decay_frac * total)

    # 2. Return learning rate for Warmup -> Stable -> Decay
    if step < warmup:
        return peak * (step + 1) / warmup
    elif step >= decay_start:
        return peak * (total - step) / (total - decay_start)
    else:
        return peak


class SimpleAdamW:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        # 1. Store parameters, hyperparameters, step counter, and zero-initialized m/v buffers
        self.params = list(params)
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = [torch.zeros_like(p) for p in self.params]  # py list can contain torch in varied shapes
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0

    @torch.no_grad()
    def step(self):
        # 1. Increment 1-indexed step counter
        self.t += 1

        # 2. Apply decoupled weight decay (2D+ weights only), update moments, bias-correct, and step
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            wd = self.weight_decay if p.ndim >= 2 else 0.0
            p_ = p * (1 - self.lr * wd)
            self.m[i] = self.betas[0] * self.m[i] + (1 - self.betas[0]) * p.grad
            self.v[i] = self.betas[1] * self.v[i] + (1 - self.betas[1]) * torch.pow(p.grad, 2)
            m_hat = self.m[i] / (1 - self.betas[0] ** self.t)
            v_hat = self.v[i] / (1 - self.betas[1] ** self.t)

            p_ = p_ - self.lr * m_hat / (torch.sqrt(v_hat) + self.eps)
            p.copy_(p_)

    def zero_grad(self):
        # 1. Reset gradients on all tracked parameters
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()
```

</details>

---

### Lab 5: Top-2 Mixture-of-Experts (MoE) Router
`PyTorch` · **Verifies:** [Note 2.6 — Mixture of Experts (MoE)](notes/2-6-mixture-of-experts.html) · [Note 1.6 — The Transformer Block](notes/1-6-the-transformer-block.html) · [Open Notebook](labs/Lab5_Top2_MoE_Router.ipynb)

**Verified:** Implemented sparse Top-2 `TopKMoE` (`E=4, k=2`) in PyTorch; matched brute-force dense expert outputs to `1e-6`, verified gradient flow into `router.weight`, and confirmed Switch Balance Loss (`1.0490` normal vs. exact `2.0000` under 2-of-4 collapse).

<details>
<summary>Preview Hand-Coded Implementation (<code>TopKMoE</code>)</summary>

```python
# [Hand-Coded — Core Implementation]
import torch
import torch.nn as nn
import torch.nn.functional as F


class TopKMoE(nn.Module):
    def __init__(self, d: int, hidden: int, n_experts: int = 4, k: int = 2):
        super().__init__()
        # 1. Store expert/routing config and define bias-free router (d -> n_experts)
        self.n_experts = n_experts
        self.k = k
        self.router = nn.Linear(d, n_experts, bias=False)

        # 2. Define n_experts independent 2-layer ReLU MLPs inside nn.ModuleList
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d, hidden, bias=False),
                nn.ReLU(),
                nn.Linear(hidden, d, bias=False),
            )
            for _ in range(n_experts)
        ])

    def forward(self, x: torch.Tensor):
        # x: (N, d)
        N, d = x.shape

        # 1. Compute router probabilities, top-k values/indices, and renormalized gate weights
        router_p = torch.softmax(self.router(x), dim=-1)
        w_g, indices = torch.topk(router_p, k=self.k, dim=-1)
        w_g = w_g / torch.sum(w_g, dim=-1, keepdim=True)

        # 2. Dispatch each active expert once and scatter weighted outputs via index_add_
        y = torch.zeros_like(x)
        counter = torch.zeros(self.n_experts, device=x.device)
        for i in range(self.n_experts):
            tok_idx, expert_idx = (indices == i).nonzero(as_tuple=True)
            if tok_idx.numel() == 0:
                continue
            x_ = x[tok_idx]                           # (t_, d)
            w_ = w_g[tok_idx, expert_idx].view(-1, 1) # (t_,) -> (t_, 1)

            expert_out = self.experts[i](x_)
            y.index_add_(0, tok_idx, expert_out * w_)

            counter[i] += tok_idx.shape[0]

        # 3. Compute scalar Switch balance loss: E * sum(f_e * P_e)
        counter = counter / (N * self.k)
        loss = self.n_experts * (counter * router_p.mean(dim=0)).sum()

        # 4. Return output tensor (N, d) and scalar balance loss
        return y, loss
```

</details>

---

## Companion Concept Notes

### Module 1: Foundations

| Chapter | Concept Note | Verified By |
| :--- | :--- | :--- |
| 1.1 | [Loss and Gradient Descent](notes/1-1-loss-and-gradient-descent.html) | — |
| 1.2 | [Backpropagation](notes/1-2-backpropagation.html) | — |
| 1.3 | [Softmax and Cross-Entropy](notes/1-3-softmax-and-cross-entropy.html) | [Lab 1](labs/Lab1_Causal_Attention.ipynb) |
| 1.4 | [Tokens and Embeddings](notes/1-4-tokens-and-embeddings.html) | — |
| 1.5 | [Attention](notes/1-5-attention.html) | [Lab 1](labs/Lab1_Causal_Attention.ipynb), [Lab 3](labs/Lab3_Multi_Head_Causal_Attention.ipynb) |
| 1.6 | [The Transformer Block](notes/1-6-the-transformer-block.html) | [Lab 2](labs/Lab2_RMSNorm_SwiGLU.ipynb), [Lab 5](labs/Lab5_Top2_MoE_Router.ipynb) |
| 1.7 | [Activation Functions](notes/1-7-activation-functions.html) | [Lab 2](labs/Lab2_RMSNorm_SwiGLU.ipynb) |
| Ref | [Transformer Flow & Tensor Dimensions](notes/transformer-flow-dimensions.html) | [Lab 3](labs/Lab3_Multi_Head_Causal_Attention.ipynb) |

### Module 2: Modern LLM Architecture & Training

| Chapter | Concept Note | Verified By |
| :--- | :--- | :--- |
| 2.1 | [Adam and AdamW](notes/2-1-adam-and-adamw.html) | [Lab 4](labs/Lab4_Custom_AdamW_WSD_LR_Schedule.ipynb) |
| 2.2 | [Normalization](notes/2-2-normalization.html) | [Lab 2](labs/Lab2_RMSNorm_SwiGLU.ipynb) |
| 2.3 | [Scaling Laws](notes/2-3-scaling-laws.html) | — |
| 2.4 | [Learning-Rate Schedules](notes/2-4-learning-rate-schedules.html) | [Lab 4](labs/Lab4_Custom_AdamW_WSD_LR_Schedule.ipynb) |
| 2.5 | [KV Cache and Quantization](notes/2-5-kv-cache-and-quantization.html) | — |
| 2.6 | [Mixture of Experts (MoE)](notes/2-6-mixture-of-experts.html) | [Lab 5](labs/Lab5_Top2_MoE_Router.ipynb) |

---

## Repository Conventions

- [`LAB_STYLE_GUIDE.md`](LAB_STYLE_GUIDE.md) — Consistent notebook layout, authorship labels, visual theme, and pre-publish quality gates.
- [`labs/labs_manifest.json`](labs/labs_manifest.json) — Structured JSON index powering portfolio cards, collapsible code previews, and bidirectional `note_to_labs` badges.
