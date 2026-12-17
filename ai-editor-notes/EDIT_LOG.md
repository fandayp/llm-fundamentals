# AI Edit Log & Multi-Thread Handoff (`llm-fundamentals`)

> **Tracked in Git** so multiple AI threads (and both work & personal machines) share the exact same handoff context.

---

## Handoff Protocol for Any AI Thread

Before editing any lab in this repository:
1. Read `LAB_STYLE_GUIDE.md` in the repo root — it is the single source of truth for notebook structure, authorship labels, LaTeX, and pre-publish gates.
2. Check the **Locked User Preferences** and **Lab Status Tracker** below so you don't re-ask already-decided questions or redo completed work.
3. After finishing an edit, **append an entry to the Edit History** and **update the Lab Status Tracker**.

---

## Locked User Preferences

- **Goal:** Showcase learning labs (`.ipynb`) alongside HTML notes on a personal portfolio website.
- **Authorship Transparency (Strictly Required):**
  - Keep the top-of-notebook **Authorship & Learning Workflow** callout identical across labs.
  - Never mix hand-coded core implementations and AI-generated tests in the same cell — always split them.
  - Preserve the user's exact hand-coded logic. Replace leftover `# TODO:` prompts with clean numbered comments (`# 1.`, `# 2.`, ...) matching Labs 1 & 2.
  - **Impersonal Technical Voice (Strictly Required):** Never use first- or second-person pronouns (`I`, `me`, `my`, `mine`, `we`, `us`, `our`, `you`, `your`) anywhere inside lab notebooks (markdown, code comments, or Matplotlib plot labels/titles/legends).
  - Standard labels:
    - `✍️ Hand-Coded — Core Implementation`
    - `🧪 AI-Generated — Self-Check Tests`
    - `📊 AI-Assisted — Visualization`
    - `🔬 AI-Assisted — Deep Dive / Study Notes`
- **Visual & Asset Strategy:**
  - **Conceptual diagrams:** External `.webp` files in `labs/assets/lab<N>/` matching the shared light-mode infographic aesthetic (`#F8F9FA` background, crisp flat vector cards, Blue `#2563EB` / Green `#16A34A` / Teal `#0D9488` / Amber `#D97706` / Purple `#7C3AED` / Coral `#DC2626` accents, and a bottom `Key Idea:` callout banner).
  - **Plots:** Executable Matplotlib code cells stored as standard notebook cell outputs using the shared light-mode `plt.rcParams` theme (copied from Lab 1 / Lab 2). Avoid giant inline base64 PNGs inside markdown cells.
  - **Visual QA:** Always visually inspect every generated diagram and every rendered Matplotlib PNG before finishing (check for legend overlaps, clipped callouts, and literal backticks in Matplotlib titles).
- **Local Execution Environment:**
  - Python 3.11 with `numpy`, `matplotlib`, `torch` (CPU), `pillow`, `ipykernel`, `jupyter_client`.
  - Both NumPy and PyTorch labs can be executed top-to-bottom locally with sequential execution counts (`1, 2, 3, ...`) and zero unintended `stderr` warnings.

---

## Lab Status Tracker

| Lab | Notebook File | Diagram Assets (`labs/assets/`) | Status | Git State |
| :--- | :--- | :--- | :--- | :--- |
| Style Guide | `LAB_STYLE_GUIDE.md` | — | Updated with Stack/Verified/Companion Note header, voice rule, URL-friendly naming & manifest gates | Committed (`36dddba`) |
| Lab 1 | `labs/Lab1_Autograd_Backprop.ipynb` | `lab1/autograd_mlp_backprop.webp` | Polished, executed (cells 1–4), visually verified, 0 pronouns | Committed (ready to push) |
| Lab 2 | `labs/Lab2_Causal_Attention.ipynb` | `lab2/causal_attention_pipeline.webp`, `lab2/qkt_matmul.webp` | Renumbered from Lab 1, re-executed (cells 1–6), 0 pronouns | Committed (ready to push) |
| Lab 3 | `labs/Lab3_RMSNorm_SwiGLU.ipynb` | `lab3/rmsnorm_swiglu_architecture.webp` | Renumbered from Lab 2, polished (cells 1–5), 0 pronouns | Committed (ready to push) |
| Lab 4 | `labs/Lab4_Multi_Head_Causal_Attention.ipynb` | `lab4/multihead_attention_architecture.webp` | Renumbered from Lab 3, polished (cells 1–5), 0 pronouns | Committed (ready to push) |
| Lab 5 | `labs/Lab5_Custom_AdamW_WSD_LR_Schedule.ipynb` | `lab5/adamw_wsd_pipeline.webp` | Renumbered from Lab 4, polished (cells 1–5), 0 pronouns | Committed (ready to push) |
| Lab 6 | `labs/Lab6_Top2_MoE_Router.ipynb` | `lab6/topk_moe_routing.webp` | Renumbered from Lab 5, polished (cells 1–4), 0 pronouns | Committed (ready to push) |
| Lab 7 | `labs/Lab7_KV_Cache_INT4_Quantizer.ipynb` | `lab7/kv_cache_int4_pipeline.webp` | Polished, executed (cells 1–4), visually verified, 0 pronouns | Committed (ready to push) |
| Lab 8 | `labs/Lab8_Inference_Engine_GQA_Sampler.ipynb` | `lab8/gqa_cache_sampler_pipeline.webp` | Merged Part 1 + Part 2, executed (cells 1–4), visually verified, 0 pronouns | Committed (ready to push) |
| Companion Notes | `notes/*.html` (14 files) | — | Module 1 (1.1–1.7), Module 2 (2.1–2.6), Transformer Flow Diagram (12 of 14 now lab-verified!) | Committed & pushed (`889f32a`) |
| Website Manifest & README | `labs/labs_manifest.json`, `README.md` | — | All 8 labs + bidirectional `note_to_labs` index (12 mapped notes) & 61 README links verified | Committed (ready to push) |
| Repo Hygiene | `.gitignore`, `ai-editor-notes/EDIT_LOG.md` | — | Tracks handoff log, ignores local Python/Jupyter clutter | Committed (ready to push) |

---

## Chronological Edit History

### 2026-12-15 — Session 1 (Labs 1 & 2 Setup + Style Guide)

1. **Created `LAB_STYLE_GUIDE.md` (committed `b88af40`)**
   - Established the 7-section lab anatomy, authorship transparency labels, external `.webp` diagram convention, shared light-mode Matplotlib theme, and pre-publish quality checklist.

2. **Formatted & Verified `labs/Lab1_Causal_Attention.ipynb` (committed `b88af40`)**
   - Split hand-coded `causal_attention()` from AI-generated self-check assertions; removed empty trailing cell; guarded optional PyTorch check and handled intentional `k=0` `NaN` warning with `np.errstate`.
   - Extracted inline base64 diagram to `labs/assets/lab1/qkt_matmul.webp` and generated matching `labs/assets/lab1/causal_attention_pipeline.webp`.
   - Added 4 executed Matplotlib plots:
     1. `5.1`: Dot-product spread vs. theoretical $\sqrt{d_k}$ + softmax saturation at $d_k=256$.
     2. `5.2`: Exponential curve $y=e^x$ (why $-\infty \to 0$ vs. $e^0=1$, safe-softmax domain) + concrete row-$t_1$ leak comparison (`0` leaks 72% weight vs. $-\infty$ = 0.00).
     3. `5.3`: 3-step Causal Attention heatmap (Scaled Scores $\to$ Mask $\to$ Weights).
     4. `6`: `np.triu(M, k)` diagonal offset grid (`k = -1, 0, 1, 2`).

3. **Installed CPU PyTorch Locally & Formatted `labs/Lab2_RMSNorm_SwiGLU.ipynb`**
   - Installed `torch 2.15.0+cpu` in local Python 3.11 for end-to-end execution of PyTorch labs.
   - Rebuilt `labs/Lab2_RMSNorm_SwiGLU.ipynb` (13 cells; shrank from 1.34 MB to ~445 KB by removing inline base64 PNGs).
   - Preserved user's hand-coded `rmsnorm`, `SwiGLU`, and `PreNormMLPBlock` logic verbatim; replaced `# TODO:` lines with numbered comments (`# 1.`, `# 2.`, `# 3.`); separated AI-generated self-checks (`Lab 2 passed!`).
   - Generated `labs/assets/lab2/rmsnorm_swiglu_architecture.webp` (Pre-Norm `RMSNorm` + `SwiGLU` vs. Classic 2-Layer MLP).
   - Added 3 executed Matplotlib plots + live PyTorch verifications:
     1. `5.1`: Reproducible `SiLU(z)` + `SiLU'(z)` vs. `ReLU` (replaced static `silu.png`).
     2. `5.2`: Reproducible $y = \sqrt{u}$ vs. $\sqrt{u+\epsilon}$ vertical-cliff curve + exploding derivative $\frac{1}{2\sqrt{u}}$ (replaced clipped static image) + live PyTorch `.backward()` proof on `torch.zeros(4)` (`nan` vs. `316.23`).
     3. `5.3`: 3-panel **Before & After `RMSNorm` + 24-Layer Pre-Norm vs. Post-Norm vs. No-Norm** live PyTorch experiment (bar chart on `[3, -1, 2, 0]`, forward stream RMS showing No-Norm exploding to `NaN` after L6, and backward relative gradient scaling showing Pre-Norm staying calmer than Post-Norm).
   - Consolidated `nn.Linear` 3D shape mechanics and `SwiGLU` (576 params) vs. `NormalMLP` (512 params) comparison into Section 6 table.

4. **Created `.gitignore` & `ai-editor-notes/EDIT_LOG.md` (committed `b7ead7e`)**
   - Added `.gitignore` for local Jupyter/Python clutter and created tracked `ai-editor-notes/EDIT_LOG.md` so multi-thread handoff notes stay organized and sync cleanly across machines.

5. **Formatted & Verified `labs/Lab3_Multi-head_Causal_Attention.ipynb` (committed `ed6cb67`)**
   - Rebuilt into 14 clean cells following `LAB_STYLE_GUIDE.md`; removed stray trailing triple-backtick in Cell 2 and empty trailing Cell 3; added concise "Expressiveness, Not Speed" callout in Section 1.
   - Preserved user's hand-coded `MultiHeadCausalAttention` logic verbatim with `# TODO:` / `# pass` replaced by clean numbered comments (`# 1.`–`# 5.`); split out AI-generated self-check tests (`Lab 3 passed!`).
   - Generated `labs/assets/lab3/multihead_attention_architecture.webp` (Fused-QKV Multi-Head Causal Attention shape journey).
   - Added 3 executed Matplotlib plots + live PyTorch verifications:
     1. `5.1`: Per-Head Causal Attention heatmaps (Head 0 vs. Head 1) + causality perturbation check (`t_4 ← 999.0` leaves `t_0..t_3` diff at `0.00`).
     2. `5.2`: Color-coded token grid proving why `.view(B, h, T, d_k)` silently scrambles tokens across heads while `.view(B, T, h, d_k).transpose(1, 2)` keeps every token intact.
     3. `6`: Contiguous `(2×3)` vs. transposed `(3×2)` RAM buffer & stride diagram + live PyTorch check showing `.is_contiguous()`, `.stride()`, catching `.view()`'s `RuntimeError`, and succeeding with `.reshape()`.

### 2026-12-16 — Session 2 (Portfolio Metadata, Manifest & Bidirectional Note ↔ Lab Links)

6. **Synced Companion Notes (`889f32a`) & Built Website Manifest + Upgraded README**
   - Pulled 14 standardized HTML concept notes in `notes/` (`1-1` through `1-7`, `2-1` through `2-6`, and `transformer-flow-dimensions.html`).
   - Updated `LAB_STYLE_GUIDE.md` and Cell 0 headers of Labs 1–3 with **Stack** pills (`NumPy`/`PyTorch`), **Verifies** links to `../notes/*.html`, and 1-line **Verified** takeaways.
   - Created `labs/labs_manifest.json` containing structured card metadata, extracted `[Hand-Coded]` `code_preview` snippets, companion Note links, diagram paths, and a reverse `note_to_labs` map for bidirectional website badges.
   - Upgraded `README.md` with compact lab cards, collapsible `<details>` code previews, and bidirectional Note ↔ Lab index tables.

7. **Formatted & Verified `labs/Lab4_Custom_AdamW_+_WSD_LR_Schedule.ipynb` (committed `9694108`)**
   - Rebuilt into 15 clean cells following `LAB_STYLE_GUIDE.md`; added Stack (`PyTorch`), `Verifies` links (Note 2.1 & Note 2.4), 1-line Verified takeaway, and Authorship banner; removed empty trailing Cell 2.
   - Preserved user's hand-coded `wsd_lr` and `SimpleAdamW` verbatim (including `# py list can contain torch in varied shapes`), replacing `# TODO:` / `# pass` with numbered comments; split out AI-generated self-check tests (`Lab 4 passed! Matched torch.optim.AdamW (max diff: 1.49e-08)`).
   - Generated `labs/assets/lab4/adamw_wsd_pipeline.webp` (One Training Step: WSD LR Schedule + Decoupled AdamW).
   - Added 3 executed & visually verified Matplotlib plots:
     1. `5.1`: WSD schedule (Warmup / Stable / Decay) vs. Cosine Decay with self-check checkpoint annotations.
     2. `5.2`: Zero-initialization bias (`m_t`, `v_t` vs. bias-corrected `m̂_t`, `v̂_t`) + correction multiplier `1/(1 - β^t)`.
     3. `5.3`: 100-step WSD parity (`SimpleAdamW` vs. `torch.optim.AdamW`, max diff `8.82e-06`) + Coupled L2 Adam vs. Decoupled AdamW weight shrinkage across large vs. small gradients.
   - Added Section 6 Deep Dive connecting `sqrt(v_hat) + eps` under `@torch.no_grad()` back to Lab 2's `RMSNorm` gradient cliff + AdamW optimizer state memory cost; folded integer `decay_start`, `p.grad is None` guard, and `p.ndim >= 2` weight-decay gating directly into `wsd_lr` / `SimpleAdamW`.
   - Updated `labs/labs_manifest.json` and `README.md` with Lab 4's card, `<details>` preview, and bidirectional badges on Note 2.1 & Note 2.4.
   - Enforced the impersonal technical voice rule (zero `I`/`me`/`my`/`we`/`you`/`your`) across all 4 labs, `LAB_STYLE_GUIDE.md`, `labs/labs_manifest.json`, and `README.md` (standardized label to `✍️ Hand-Coded — Core Implementation`).

8. **Formatted & Verified `labs/Lab5_Top2_MoE_Router.ipynb` + URL-Friendly Renames (committed `36dddba`)**
   - Rebuilt into 13 clean cells following `LAB_STYLE_GUIDE.md` (strictly impersonal voice verified: `0` pronouns across Labs 1–5); added `PyTorch` stack pill, `Verifies` links (Note 2.6 & Note 1.6), 1-line Verified takeaway, and Authorship banner; deleted empty trailing Cell 3.
   - Consolidated Cells 1 & 2 to keep the single-pass `(indices == i).nonzero(as_tuple=True)` + `y.index_add_` implementation as `✍️ Hand-Coded — Core Implementation` (adding an `if tok_idx.numel() == 0: continue` guard and numbered comments), while comparing it against the nested `(E × k)` loop in Section 6.
   - Rendered crisp vector diagram `labs/assets/lab5/topk_moe_routing.webp` (1344×756, matching Labs 1–4 palette) when `image-generator` returned HTTP 503.
   - Added 2 executed & visually verified Matplotlib plots:
     1. `5.1`: Live `16 × 4` sparse Top-2 gate matrix heatmap + Healthy (`L_bal = 1.049`) vs. 2-of-4 Collapsed (`L_bal = 2.000`) routed token fraction bars.
     2. `5.2`: Switch Balance Loss sweep vs. router collapse bias (top-2 → `2.0`, top-1 → `4.0`) + Total Stored Capacity vs. Active Per-Token Parameters scaling (`E = 2..16`).
   - Updated `labs/labs_manifest.json` and `README.md` with Lab 5 card, `<details>` preview, and bidirectional badges on Note 2.6 & Note 1.6.
   - Standardized URL-friendly filenames (`Lab3_Multi_Head_Causal_Attention.ipynb`, `Lab4_Custom_AdamW_WSD_LR_Schedule.ipynb`, `Lab5_Top2_MoE_Router.ipynb`) across all notebooks, `labs/labs_manifest.json`, `README.md`, and `LAB_STYLE_GUIDE.md`.

### 2026-12-17 — Session 3 (Full 8-Lab Renumbering + Backprop, KV Cache/INT4, and GQA/Sampler Labs)

9. **Renumbered Existing Labs 1–5 → Labs 2–6**
   - Shifted `labs/assets/lab1..5` → `labs/assets/lab2..6` and renamed notebooks cleanly (`Lab2_Causal_Attention`, `Lab3_RMSNorm_SwiGLU`, `Lab4_Multi_Head_Causal_Attention`, `Lab5_Custom_AdamW_WSD_LR_Schedule`, `Lab6_Top2_MoE_Router`).
   - Updated all internal titles, `assets/labN/` paths, stdout strings, and cross-lab callbacks (`Lab 2` → `Lab 3`), and re-executed Lab 2 so its rendered Plot 2 title also says `(Lab 2 Scores)`.

10. **Built & Verified New Labs 1, 7, and 8**
    - **Lab 1 (`labs/Lab1_Autograd_Backprop.ipynb`):** Scalar `Value` autograd + 2-layer ReLU MLP manual backprop (removed 10 debug shape prints; verified centred finite-diff errors `~1e-10`). Rendered `labs/assets/lab1/autograd_mlp_backprop.webp` + 2 plots (shared-node `e * e` accumulation & `tanh'` curve; finite-diff parity + 300-step pure-NumPy sine fit).
    - **Lab 7 (`labs/Lab7_KV_Cache_INT4_Quantizer.ipynb`):** `kv_cache_attention_step` (`is None` cleanup; matched full SDPA to `2.38e-07`) + `quantize_int4_group`/`dequantize_int4_group` (`RMSE 0.430 → 0.231`). Rendered `labs/assets/lab7/kv_cache_int4_pipeline.webp` + 2 plots ($O(T)$ vs. $O(T^2)$ decode MACs + parity; Note 2.5 4-weight INT4 example + outlier error histogram).
    - **Lab 8 (`labs/Lab8_Inference_Engine_GQA_Sampler.ipynb`):** Merged `Lab7_Part_1` (`StaticKVCache`, `gqa_cached_attention` with prefill/decode/chunked prefill) + `Lab7_Part_2` (`sample_next_token`, fixed `if temperature == 0.0:` greedy check + out-of-place `.scatter`). Rendered `labs/assets/lab8/gqa_cache_sampler_pipeline.webp` + 2 plots (GQA VRAM savings + 3-mode causal masks; Temperature scaling + Top-$p=0.80$ right-shift nucleus walkthrough).
    - Synced `labs/labs_manifest.json` (8 labs, 12 mapped companion notes) and `README.md` (61 links verified); verified `0` first/second-person pronouns across all 8 notebooks.

---

## Quick Workflow for the Next AI Thread (When `LabN_*.ipynb` Arrives)

1. Inspect the raw notebook (extract any inline base64 images to inspect them, note hand-coded vs. AI-generated cells, check for `# TODO:` lines or warnings).
2. Propose any new diagrams/plots (and confirm authorship of ambiguous cells if needed).
3. Save external conceptual diagrams to `labs/assets/lab<N>/*.webp`.
4. Format the notebook per `LAB_STYLE_GUIDE.md` (including Stack pill, `../notes/*.html` Verifies links, and 1-line Verified takeaway in Cell 0), execute all cells sequentially (`1..K`) with zero errors/`stderr`, and visually inspect every generated diagram and Matplotlib plot PNG.
5. Update `labs/labs_manifest.json` (new lab entry + `note_to_labs` reverse index + extracted `[Hand-Coded]` snippet), `README.md` (card, `<details>` preview, and Note table badge), and this `ai-editor-notes/EDIT_LOG.md`.
