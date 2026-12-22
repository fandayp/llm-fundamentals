# llm-fundamentals

A structured study log combining **from-scratch implementation labs** and **end-to-end capstone models** (Jupyter notebooks in `labs/`) with **companion concept notes** (standalone HTML pages in `notes/`).

> **Authorship & Transparency:** Core algorithm implementations inside each lab are hand-coded from scratch to verify the math and build intuition. Concept notes, lab self-check assertions, visualization helpers, and diagrams are AI-assisted and explicitly labeled per cell/page.

---

## Implementation Labs

Machine-readable metadata (stack pills, verified takeaways, bidirectional Note ↔ Lab links, and extracted hand-coded code snippets for website rendering) lives in [`labs/labs_manifest.json`](labs/labs_manifest.json).

### Lab 1: Scalar Autograd (Value) & 2-Layer MLP Backpropagation
`NumPy` · **Verifies:** [Note 1.2 — Backpropagation](notes/1-2-backpropagation.html) · [Note 1.1 — Loss and Gradient Descent](notes/1-1-loss-and-gradient-descent.html) · [Open Notebook](labs/Lab1_Autograd_Backprop.ipynb)

**Verified:** Built scalar Value autograd (+, *, -, tanh, topological backward) and manual 2-layer ReLU MLP backprop in NumPy; verified shared-node e * e (w.grad = -12.0, b.grad = -6.0), tanh derivative (0.7864), and all 4 MLP parameter gradients against centred finite differences within 1e-6.

<details>
<summary>Preview Hand-Coded Implementation (<code>Value</code>, <code>mlp_forward_backward</code>)</summary>

```python
# [Hand-Coded — Core Implementation]
import math
import numpy as np


class Value:
    def __init__(self, data, parents=(), local=()):
        self.parents = parents
        self.data = data
        self.local = local
        self.grad = 0.0

    def __add__(self, other):
        if not isinstance(other, Value):
            other = Value(other)
        return Value(self.data + other.data, (self, other), (1, 1))

    def __mul__(self, other):
        if not isinstance(other, Value):
            other = Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __sub__(self, other):
        if not isinstance(other, Value):
            other = Value(other)
        return Value(self.data - other.data, (self, other), (1, -1))

    def tanh(self):
        return Value(math.tanh(self.data), (self,), (1 - math.tanh(self.data) ** 2,))

    def backward(self):
        # 1. Build topological ordering of computation graph nodes
        path, seen = [], set()

        def get_path(val):
            # Python hashes object identity (id), so distinct Value nodes with equal data stay separate
            if val not in seen:
                seen.add(val)
                for p in val.parents:
                    get_path(p)
                path.append(val)

        get_path(self)

        # 2. Propagate upstream gradients in reverse order, accumulating (+=) on shared nodes
        self.grad = 1.0
        for node in reversed(path):
            for p, g in zip(node.parents, node.local):
                p.grad += node.grad * g


def mlp_forward_backward(X, y, W1, b1, W2, b2):
    # 1. Forward pass: Linear 1 -> ReLU -> Linear 2 -> MSE loss
    N, dout = y.shape
    z1 = X @ W1 + b1
    h1 = np.maximum(z1, 0)
    y_hat = h1 @ W2 + b2
    M = N * dout
    loss = (1 / M) * np.sum((y_hat - y) ** 2)

    # 2. Backward pass: MSE -> Layer 2 -> ReLU -> Layer 1
    dy_hat = (2 / M) * (y_hat - y)
    db2 = dy_hat.sum(axis=0)
    dW2 = h1.T @ dy_hat
    dh1 = dy_hat @ W2.T
    dz1 = dh1 * (z1 > 0).astype(int)
    db1 = dz1.sum(axis=0)
    dW1 = X.T @ dz1

    return loss, dW1, db1, dW2, db2
```

</details>

---

### Lab 2: Scaled Dot-Product Causal Attention
`NumPy` · **Verifies:** [Note 1.5 — Attention](notes/1-5-attention.html) · [Note 1.3 — Softmax & Cross-Entropy](notes/1-3-softmax-and-cross-entropy.html) · [Open Notebook](labs/Lab2_Causal_Attention.ipynb)

**Verified:** Implemented single-head scaled dot-product causal attention from scratch in NumPy; verified probability row-sums (1.0), exact zero future weights (k=1 mask), token-0 identity (out[0] == V[0]), and reference output within 1e-4.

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

### Lab 3: Pre-Norm RMSNorm + SwiGLU MLP Block
`PyTorch` · **Verifies:** [Note 1.6 — The Transformer Block](notes/1-6-the-transformer-block.html) · [Note 1.7 — Activation Functions](notes/1-7-activation-functions.html) · [Note 2.2 — Normalization](notes/2-2-normalization.html) · [Open Notebook](labs/Lab3_RMSNorm_SwiGLU.ipynb)

**Verified:** Built Pre-Norm RMSNorm + bias-free SwiGLU in PyTorch; matched Note 1.6's worked RMSNorm example ([3, -1, 2, 0]) to 1e-4, verified 576 parameters (3 × 8 × 24), and confirmed finite backward gradients via sqrt(ms + eps).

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

### Lab 4: Multi-Head Causal Attention
`PyTorch` · **Verifies:** [Note 1.5 — Attention](notes/1-5-attention.html) · [Transformer Flow & Dimensions](notes/transformer-flow-dimensions.html) · [Open Notebook](labs/Lab4_Multi_Head_Causal_Attention.ipynb)

**Verified:** Implemented fused-QKV Multi-Head Causal Attention (F.scaled_dot_product_attention, is_causal=True) in PyTorch; verified (2, 5, 8) shape preservation, 4d² = 256 parameters, and strict causality (0.00 diff on t_0..t_3 when t_4 = 999.0).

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

### Lab 5: Custom AdamW Optimizer + WSD Learning-Rate Schedule
`PyTorch` · **Verifies:** [Note 2.1 — Adam and AdamW](notes/2-1-adam-and-adamw.html) · [Note 2.4 — Learning-Rate Schedules](notes/2-4-learning-rate-schedules.html) · [Open Notebook](labs/Lab5_Custom_AdamW_WSD_LR_Schedule.ipynb)

**Verified:** Implemented wsd_lr and SimpleAdamW from scratch in PyTorch; verified exact WSD schedule checkpoints (t = 0, 100, 500, 900, 999) to 1e-9 and matched torch.optim.AdamW parameter updates within 1e-6 over multi-step WSD training.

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

### Lab 6: Top-2 Mixture-of-Experts (MoE) Router
`PyTorch` · **Verifies:** [Note 2.6 — Mixture of Experts (MoE)](notes/2-6-mixture-of-experts.html) · [Note 1.6 — The Transformer Block](notes/1-6-the-transformer-block.html) · [Open Notebook](labs/Lab6_Top2_MoE_Router.ipynb)

**Verified:** Implemented sparse Top-2 TopKMoE (E=4, k=2) in PyTorch; matched brute-force dense expert outputs to 1e-6, verified gradient flow into router.weight, and confirmed Switch Balance Loss (1.0490 normal vs. exact 2.0000 under 2-of-4 collapse).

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

### Lab 7: Single-Token KV Cache Step & Group INT4 Quantizer
`PyTorch` · **Verifies:** [Note 2.5 — KV Cache and Quantization](notes/2-5-kv-cache-and-quantization.html) · [Note 1.5 — Attention](notes/1-5-attention.html) · [Open Notebook](labs/Lab7_KV_Cache_INT4_Quantizer.ipynb)

**Verified:** Built incremental kv_cache_attention_step and group-wise INT4 quantizer in PyTorch; matched full causal SDPA within 1e-6 (2.38e-07), matched Note 2.5's 4-weight INT4 example, verified all-zero block safety, and cut outlier RMSE from 0.430 to 0.231 (group-32).

<details>
<summary>Preview Hand-Coded Implementation (<code>kv_cache_attention_step</code>, <code>quantize_int4_group</code>, <code>dequantize_int4_group</code>)</summary>

```python
# [Hand-Coded — Core Implementation]
import math
import torch
import torch.nn.functional as F


def kv_cache_attention_step(q_new, k_new, v_new, k_cache=None, v_cache=None):
    # q_new, k_new, v_new: (B, H, 1, d_k)
    # k_cache, v_cache: None or (B, H, T_past, d_k)
    B, H, _, d_k = q_new.shape

    # 1. Append k_new, v_new to k_cache, v_cache along dim=2 (handling empty initial cache)
    if k_cache is None:
        k_cache = k_new
    else:
        k_cache = torch.cat([k_cache, k_new], dim=2)

    if v_cache is None:
        v_cache = v_new
    else:
        v_cache = torch.cat([v_cache, v_new], dim=2)

    # 2. Compute scaled dot-product attention for q_new against all cached K, V
    out = torch.softmax((q_new @ k_cache.permute(0, 1, 3, 2)) / math.sqrt(d_k), dim=-1) @ v_cache

    # 3. Return single-token output (B, H, 1, d_k) and updated caches
    return out, k_cache, v_cache


def quantize_int4_group(w: torch.Tensor, group_size: int = 32):
    # 1. Save original shape and group weights into (-1, group_size)
    orig_shape = w.shape
    w = w.reshape(-1, group_size)

    # 2. Compute per-group symmetric INT4 scale (clamped at 1e-8 to avoid 0/0 NaN)
    s = torch.clamp(w.abs().max(dim=1, keepdim=True).values, min=1e-8) / 7

    # 3. Round, clamp to [-7, 7], and store as int8
    q = torch.clip(torch.round(w / s), min=-7, max=7).to(torch.int8)

    return q, s, orig_shape


def dequantize_int4_group(q: torch.Tensor, scale: torch.Tensor, orig_shape) -> torch.Tensor:
    # 1. Cast quantized integers to float, multiply by per-group scale, and restore shape
    w_hat = q.to(torch.float) * scale
    return w_hat.reshape(orig_shape)
```

</details>

---

### Lab 8: LLM Inference Engine — Static GQA KV Cache & Top-k / Top-p Sampler
`PyTorch` · **Verifies:** [Note 2.5 — KV Cache and Quantization](notes/2-5-kv-cache-and-quantization.html) · [Note 1.5 — Attention](notes/1-5-attention.html) · [Note 1.3 — Softmax and Cross-Entropy](notes/1-3-softmax-and-cross-entropy.html) · [Open Notebook](labs/Lab8_Inference_Engine_GQA_Sampler.ipynb)

**Verified:** Built StaticKVCache, mode-aware GQA attention (H_q=8, H_kv=2), and sample_next_token in PyTorch; matched full causal GQA SDPA within 1e-6 across prefill + decode + chunked prefill, and verified greedy (T=0), pure temperature, top_k=2, and right-shifted top_p=0.80 sampling.

<details>
<summary>Preview Hand-Coded Implementation (<code>StaticKVCache</code>, <code>gqa_cached_attention</code>, <code>sample_next_token</code>)</summary>

```python
# [Hand-Coded — Core Implementation]
import torch
import torch.nn.functional as F


class StaticKVCache:
    def __init__(self, B, H_kv, max_seq_len, d_k, dtype=torch.float32):
        # 1. Pre-allocate fixed K/V buffers and initialize sequence cursor
        self.k_cache = torch.zeros(B, H_kv, max_seq_len, d_k, dtype=dtype)
        self.v_cache = torch.zeros(B, H_kv, max_seq_len, d_k, dtype=dtype)
        self.pos = 0

    def update(self, k_new, v_new):
        # 2. Write incoming (B, H_kv, T, d_k) slice in-place and advance cursor
        B, H_kv, T, d_k = k_new.shape
        self.k_cache[:, :, self.pos:self.pos + T, :] = k_new
        self.v_cache[:, :, self.pos:self.pos + T, :] = v_new
        self.pos += T

        return self.k_cache[:, :, :self.pos, :], self.v_cache[:, :, :self.pos, :]


def gqa_cached_attention(q, k_new, v_new, cache):
    _, H_q, T_q, _ = q.shape
    _, H_kv, _, _ = k_new.shape

    # 1. Append new K/V into static cache and expand KV heads to match H_q
    k, v = cache.update(k_new, v_new)
    k = k.repeat_interleave(H_q // H_kv, dim=1)
    v = v.repeat_interleave(H_q // H_kv, dim=1)

    # 2. Dispatch mode-aware SDPA: single-token decode, full prefill, or chunked prefill
    T_k = k.shape[2]
    if T_q == 1:
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    elif T_q == T_k:
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    else:
        mask = torch.ones(T_q, T_k, dtype=torch.bool, device=q.device).tril(diagonal=T_k - T_q)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    return out


def sample_next_token(logits, temperature=1.0, top_k=None, top_p=None):
    # 1. Greedy shortcut when temperature == 0.0 (avoids division by zero)
    if temperature == 0.0:
        return logits.argmax().item()

    # 2. Scale logits by temperature (clones/creates a fresh tensor so caller's logits stay untouched)
    logits = logits / temperature

    # 3. Optional Top-k filtering: mask values strictly below the k-th largest logit
    if top_k is not None:
        thresh = torch.topk(logits, top_k).values[-1]
        mask = logits < thresh
        logits = logits.masked_fill(mask, float("-inf"))

    # 4. Optional Top-p (nucleus) filtering with right-shift to retain the threshold-crossing token
    if top_p is not None:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cum_probs > top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = logits.scatter(0, sorted_idx, sorted_logits)

    # 5. Convert filtered logits to probabilities and sample one token ID
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, 1).item()
```

</details>

---

## Capstone Projects: MiniLlama-ID

End-to-end character-level language models trained for 6,000 steps on an Indonesian names corpus (`names_id_full.txt`), assembling the primitives verified in Labs 1–8 into a direct **iso-FLOPs Dense vs. Sparse Top-2 MoE** comparison.

| Model | MLP Architecture | Total Params | Active Params / Token | Pre-Decay Val CE (Step 4800) | Final Val CE (Step 5999) | Balance / Routing Diagnostic | Notebook |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| **MiniLlama-ID Baseline** | Dense `SwiGLU` (`d_ff=352`) | 749,312 | 749,312 | 1.718 | 1.605 | `-0.113` WSD cooldown drop | [Open](labs/minillama_id_baseline.ipynb) |
| **MiniLlama-ID MoE** | 4-Expert Top-2 `TopKMoE` (`hidden=176`) | 1,292,032 | 751,360 | 1.709 | **1.601** | `val_bal=1.010`, `1.24x–1.45x` load, emergent vowel/consonant/word-start specialization | [Open](labs/minillama_id_moe.ipynb) |

![MiniLlama-ID Dense Baseline vs. Iso-FLOPs Top-2 MoE Training and Balance Recovery](labs/assets/minillama_id/baseline_vs_moe_training.png)

![MiniLlama-ID MoE Validation-Batch Router X-Ray Specialization Heatmap](labs/assets/minillama_id/moe_router_xray_heatmap.png)

### Capstone 1: MiniLlama-ID — Character-Level Dense Baseline
`PyTorch` · **Verifies:** [Note 1.6 — The Transformer Block](notes/1-6-the-transformer-block.html) · [Note 1.5 — Attention](notes/1-5-attention.html) · [Note 2.1 — Adam and AdamW](notes/2-1-adam-and-adamw.html) · [Note 2.4 — Learning-Rate Schedules](notes/2-4-learning-rate-schedules.html) · [Note 2.5 — KV Cache and Quantization](notes/2-5-kv-cache-and-quantization.html) · [Open Notebook](labs/minillama_id_baseline.ipynb) · [Colab](https://colab.research.google.com/github/fandayp/llm-fundamentals/blob/main/labs/minillama_id_baseline.ipynb)

**Verified:** Trained 4-layer dense `MiniLlama` (749K params, `d_model=128`, `d_ff=352`, GQA `4Q/2KV`) for 6,000 steps on `names_id_full.txt`; validation CE dropped `3.432` → `1.718` (pre-decay) → `1.605` (`-0.113` WSD cooldown gain) and KV-cached sampling generated novel Indonesian names.

<details>
<summary>Preview Hand-Coded Implementation (<code>MiniLlama</code>)</summary>

```python
class MiniLlama(nn.Module):
    """Decoder-only language model with weight-tied token embeddings and output head."""

    def __init__(self,
                 vocab_size,
                 max_seq_len,
                 d,
                 hidden,
                 n_layers,
                 n_q_heads,
                 n_kv_heads,
                 eps=1e-5):
        super().__init__()

        self.tok_emb = nn.Embedding(vocab_size, d)
        self.pos_emb = nn.Embedding(max_seq_len, d)
        self.blocks = nn.ModuleList([
            TransformerBlock(d, hidden, n_q_heads, n_kv_heads, eps)
            for _ in range(n_layers)
        ])
        self.norm_f = RMSNorm(eps)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)

        # Tie input token embedding and output projection weights
        self.lm_head.weight = self.tok_emb.weight
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)

    def forward(self, x, caches=None, start_pos=0):
        B, T = x.shape

        assert start_pos + T <= self.pos_emb.num_embeddings, "start_pos + T cant be > max_seq_len"

        # Compute absolute position indices starting at start_pos (nonzero during KV-cached decode)
        pos_i = torch.arange(start_pos, start_pos + T, device=x.device)
        h = self.tok_emb(x) + self.pos_emb(pos_i)

        for i, block in enumerate(self.blocks):
            cache=None if caches is None else caches[i]
            h = block(h, cache)

        h = self.norm_f(h)
        logits = self.lm_head(h)

        return logits
```

</details>

### Capstone 2: MiniLlama-ID MoE — Iso-FLOPs Sparse Top-2 MoE
`PyTorch` · **Verifies:** [Note 2.6 — Mixture of Experts (MoE)](notes/2-6-mixture-of-experts.html) · [Note 1.6 — The Transformer Block](notes/1-6-the-transformer-block.html) · [Note 2.4 — Learning-Rate Schedules](notes/2-4-learning-rate-schedules.html) · [Note 2.5 — KV Cache and Quantization](notes/2-5-kv-cache-and-quantization.html) · [Open Notebook](labs/minillama_id_moe.ipynb) · [Colab](https://colab.research.google.com/github/fandayp/llm-fundamentals/blob/main/labs/minillama_id_moe.ipynb)

**Verified:** Trained 4-layer, 4-expert Top-2 `MiniLlamaMoE` (1.29M total / 751K active params) for 6,000 steps; beat dense baseline (`1.601` vs. `1.605` val CE), rescued Layer 2 imbalance from `9562.75x` → `1.24x` (`val_bal = 1.010`), and revealed emergent vowel/consonant/word-start specialization.

<details>
<summary>Preview Hand-Coded Implementation (<code>TopKMoE</code>)</summary>

```python
class TopKMoE(nn.Module):
    """Sparse Top-k Mixture-of-Experts layer with Switch auxiliary load-balancing loss."""

    def __init__(self, d, hidden, n_experts=4, k=2):
        super().__init__()

        self.n_experts = n_experts
        self.k = k
        self.router = nn.Linear(d, n_experts, bias=False)
        self.experts = nn.ModuleList([
            SwiGLU(d, hidden)
            for _ in range(n_experts)
        ])

    def forward(self, x, token_mask=None):
        B, T, d = x.shape

        # Flatten batch and sequence dimensions to route tokens independently
        x = x.reshape(-1, d)
        N, d = x.shape

        # Compute router probabilities and select top-k experts per token
        probs = F.softmax(self.router(x), dim=-1)
        weights, top_indices = torch.topk(probs, k=self.k, dim=-1)

        # Renormalize selected top-k gate weights to sum to 1 per token
        weights = weights / weights.sum(dim=-1, keepdim=True)

        # Dispatch routed tokens to each expert and accumulate weighted outputs
        y = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            tok_i, expert_i = (top_indices==i).nonzero(as_tuple=True)
            if tok_i.numel() > 0:
                w = weights[tok_i, expert_i].view(-1, 1)
                out = expert(x[tok_i])
                y.index_add_(0, tok_i, out * w)

        y = y.reshape(B, T, d)

        # Exclude <PAD> tokens from the Switch load-balancing loss when token_mask is provided
        if token_mask is not None:
            p_valid = probs[token_mask]
            top_indices_valid = top_indices[token_mask]
        else:
            p_valid = probs
            top_indices_valid = top_indices

        # Switch Transformer balance loss: E * sum(f_e * P_e), minimized at 1.0 under uniform load
        exp_counts = torch.bincount(top_indices_valid.reshape(-1), minlength=self.n_experts)
        fe = exp_counts / top_indices_valid.numel()
        pe = p_valid.mean(dim=0)

        loss = self.n_experts * (fe * pe).sum()

        # Store detached routing decisions for post-hoc expert load & X-ray inspection
        self.last_top_i = top_indices.detach().reshape(B, T, self.k)
        self.last_weights = weights.detach().reshape(B, T, self.k)

        return y, loss
```

</details>

---

## Companion Concept Notes

### Module 1: Foundations

| Chapter | Concept Note | Verified By |
| :--- | :--- | :--- |
| 1.1 | [Loss and Gradient Descent](notes/1-1-loss-and-gradient-descent.html) | [Lab 1](labs/Lab1_Autograd_Backprop.ipynb) |
| 1.2 | [Backpropagation](notes/1-2-backpropagation.html) | [Lab 1](labs/Lab1_Autograd_Backprop.ipynb) |
| 1.3 | [Softmax and Cross-Entropy](notes/1-3-softmax-and-cross-entropy.html) | [Lab 2](labs/Lab2_Causal_Attention.ipynb), [Lab 8](labs/Lab8_Inference_Engine_GQA_Sampler.ipynb) |
| 1.4 | [Tokens and Embeddings](notes/1-4-tokens-and-embeddings.html) | — |
| 1.5 | [Attention](notes/1-5-attention.html) | [Lab 2](labs/Lab2_Causal_Attention.ipynb), [Lab 4](labs/Lab4_Multi_Head_Causal_Attention.ipynb), [Lab 7](labs/Lab7_KV_Cache_INT4_Quantizer.ipynb), [Lab 8](labs/Lab8_Inference_Engine_GQA_Sampler.ipynb) |
| 1.6 | [The Transformer Block](notes/1-6-the-transformer-block.html) | [Lab 3](labs/Lab3_RMSNorm_SwiGLU.ipynb), [Lab 6](labs/Lab6_Top2_MoE_Router.ipynb) |
| 1.7 | [Activation Functions](notes/1-7-activation-functions.html) | [Lab 3](labs/Lab3_RMSNorm_SwiGLU.ipynb) |
| Ref | [Transformer Flow & Tensor Dimensions](notes/transformer-flow-dimensions.html) | [Lab 4](labs/Lab4_Multi_Head_Causal_Attention.ipynb) |

### Module 2: Modern LLM Architecture & Training

| Chapter | Concept Note | Verified By |
| :--- | :--- | :--- |
| 2.1 | [Adam and AdamW](notes/2-1-adam-and-adamw.html) | [Lab 5](labs/Lab5_Custom_AdamW_WSD_LR_Schedule.ipynb) |
| 2.2 | [Normalization](notes/2-2-normalization.html) | [Lab 3](labs/Lab3_RMSNorm_SwiGLU.ipynb) |
| 2.3 | [Scaling Laws](notes/2-3-scaling-laws.html) | — |
| 2.4 | [Learning-Rate Schedules](notes/2-4-learning-rate-schedules.html) | [Lab 5](labs/Lab5_Custom_AdamW_WSD_LR_Schedule.ipynb) |
| 2.5 | [KV Cache and Quantization](notes/2-5-kv-cache-and-quantization.html) | [Lab 7](labs/Lab7_KV_Cache_INT4_Quantizer.ipynb), [Lab 8](labs/Lab8_Inference_Engine_GQA_Sampler.ipynb) |
| 2.6 | [Mixture of Experts (MoE)](notes/2-6-mixture-of-experts.html) | [Lab 6](labs/Lab6_Top2_MoE_Router.ipynb), [MiniLlama-ID MoE](labs/minillama_id_moe.ipynb) |

### Module 3: Retrieval, Agents & Evaluation

| Chapter | Concept Note | Verified By |
| :--- | :--- | :--- |
| 3.1 | [Hybrid RAG: BM25, Cosine Similarity & RRF](notes/3-1-hybrid-rag.html) | — |
| 3.2 | [Tool Calling, MCP (SDK v2) & Zero-Hallucination Guardrails](notes/3-2-tool-calling-mcp-guardrails.html) | — |
| 3.3 | [Evals & LLM-as-a-Judge](notes/3-3-evals-and-llm-as-a-judge.html) | — |
| 3.4 | [Scaling & Reranking RAG: HNSW & Cross-Encoders](notes/3-4-hnsw-and-reranking.html) | — |

---

## Repository Conventions

- [`LAB_STYLE_GUIDE.md`](LAB_STYLE_GUIDE.md) — Consistent notebook layout, authorship labels, impersonal voice rule, URL-friendly filenames, visual theme, and pre-publish quality gates.
- [`labs/labs_manifest.json`](labs/labs_manifest.json) — Structured JSON index powering portfolio cards, collapsible code previews, and bidirectional `note_to_labs` badges.
