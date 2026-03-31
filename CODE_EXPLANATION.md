# CT-MRI Fusion Network — Detailed Line-by-Line Explanation

> **File:** `pyt.py`  
> **Purpose:** Fuse a CT scan and an MRI scan into a single image retaining CT's bone/edge detail and MRI's soft-tissue contrast, using a VMamba (state-space model) based U-Net architecture.

---

## Table of Contents
1. [Normalization Functions](#1-normalization-functions)
2. [PatchEmbed](#2-patchembed)
3. [PatchMerge](#3-patchmerge)
4. [UpBlock](#4-upblock)
5. [VSSBlock](#5-vssblock-vision-state-space-block)
6. [VisionMambaEncoderStage](#6-visionmambaencoderstage)
7. [FusionBlock](#7-fusionblock)
8. [MambaFusionNet](#8-mambafusionnet-full-network)
9. [Loss Functions](#9-loss-functions)
10. [Training Loop](#10-training-loop)
11. [Research Papers Behind Each Component](#11-research-papers)

---

## 1. Normalization Functions

### `normalize_ct(x, window=(-80.0, 120.0))`

| Line | What it does | Why |
|---|---|---|
| `lo, hi = window` | Unpacks the HU window bounds (default: soft-tissue) | Different clinical tasks use different windows (bone, lung, etc.) |
| `x = torch.clamp(x, lo, hi)` | Clips all values to [lo, hi] | Anything outside the window is clinically irrelevant and would skew normalization |
| `x = (x - lo) / (hi - lo)` | Linear rescale to [0, 1] | Neural networks train better on [0,1] inputs; this is simple min-max within the window |

### `normalize_mri(x, eps=1e-6)`

| Line | What it does | Why |
|---|---|---|
| `b = x.view(x.size(0), -1)` | Flatten each sample to 1D (keeps batch dim) | We need per-sample min/max, not per-batch |
| `minv = b.min(dim=1, keepdim=True)[0].view(-1,1,1,1)` | Find min value per sample, reshape to broadcast | `.min()` returns (values, indices); we take `[0]` for values |
| `maxv = b.max(...)` | Same for maximum | |
| `x = (x - minv) / (maxv - minv + eps)` | Per-sample min-max normalization | `eps` prevents division by zero if the image is constant (e.g., all-black) |

**Key design decision:** CT uses a *fixed* clinical window; MRI uses *adaptive* per-sample normalization because MRI intensities are scanner-dependent and have no absolute physical meaning.

---

## 2. PatchEmbed

```python
self.proj = nn.Conv2d(in_ch, embed_dim, kernel_size=patch_size, stride=patch_size)
```

| Parameter | Value | Effect |
|---|---|---|
| `kernel_size=patch_size` | 4 | Each filter covers a 4×4 pixel patch |
| `stride=patch_size` | 4 | Non-overlapping — every pixel belongs to exactly one patch |
| `out_channels=embed_dim` | 96 | Each 4×4 patch is projected to a 96-dimensional vector |

**Input:** `(B, 1, 256, 256)` → **Output:** `(B, 96, 64, 64)` — a 64×64 grid of 96-dim tokens.

This is mathematically equivalent to flattening 4×4 patches and multiplying by a weight matrix, but the Conv2d is more efficient on GPU.

---

## 3. PatchMerge

```python
self.reduction = nn.Conv2d(dim, 2 * dim, kernel_size=2, stride=2)
self.norm = nn.LayerNorm(2 * dim)
```

| Line | Effect |
|---|---|
| `Conv2d(dim, 2*dim, 2, stride=2)` | Halves spatial resolution, doubles channels. A 2×2 kernel with stride 2 means each output pixel aggregates a 2×2 region. |
| `LayerNorm(2*dim)` | Normalizes across the channel dimension. This stabilizes the doubled channel values after the strided conv. |

**Why it's needed:** In a U-Net, the encoder must produce features at *multiple resolutions*. PatchMerge is how we go from one resolution to the next (like "pooling" in a CNN, but learned).

---

## 4. UpBlock

```python
nn.Conv2d(in_ch, out_ch * (scale ** 2), kernel_size=3, padding=1)   # ①
nn.PixelShuffle(scale)                                                # ②
nn.GELU()                                                             # ③
nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)                  # ④
nn.GELU()                                                             # ⑤
```

| Step | Shape change | Purpose |
|---|---|---|
| ① Conv | `(B, in_ch, H, W)` → `(B, out_ch*4, H, W)` | Produces 4× the output channels (because scale=2, so 2²=4) |
| ② PixelShuffle | `(B, out_ch*4, H, W)` → `(B, out_ch, 2H, 2W)` | Rearranges channel pixels into spatial positions — every group of 4 channels becomes a 2×2 spatial block |
| ③ GELU | Same shape | Smooth non-linearity (Gaussian Error Linear Unit) |
| ④ Conv | Same shape | Refines the upsampled features to fix checkerboard artifacts |
| ⑤ GELU | Same shape | Another non-linearity |

**Why PixelShuffle over bilinear?** Bilinear interpolation is a fixed formula — it can't learn sharp edges. PixelShuffle learns the upsampling, producing sharper outputs.

---

## 5. VSSBlock (Vision State-Space Block)

This is the core building block. In real VMamba, the depthwise conv is replaced with a **2D Selective Scan (SS2D)** that scans the image in 4 directions.

### Forward pass explained:

```python
# Step A: SSM branch
x_n = self.norm1(x.flatten(2).transpose(1, 2))     # ①②③
x_n = x_n.transpose(1, 2).view(B, C, H, W)         # ④
ssm_out = self.dwconv(x_n)                          # ⑤
x = x + self.dropout(ssm_out)                       # ⑥

# Step B: MLP branch
x_n2 = self.norm2(x.flatten(2).transpose(1, 2))     # ⑦
x_n2 = x_n2.transpose(1, 2).view(B, C, H, W)       # ⑧
x = x + self.dropout(self.channel_mlp(x_n2))        # ⑨
```

| Step | Shape | What's happening |
|---|---|---|
| ① `flatten(2)` | `(B,C,H,W)` → `(B,C,H*W)` | Merge spatial dims into sequence |
| ② `transpose(1,2)` | → `(B,H*W,C)` | LayerNorm expects channel-last |
| ③ `norm1(...)` | Same shape | Normalize each token's channel vector |
| ④ `transpose + view` | → `(B,C,H,W)` | Convert back for Conv2d |
| ⑤ `dwconv` | Same shape | Depthwise conv (placeholder for SS2D scan) |
| ⑥ `x + dropout(ssm_out)` | Same shape | **RESIDUAL 1** — add SSM output to input |
| ⑦⑧ | Same as ①-④ | Normalize again for MLP branch |
| ⑨ `x + channel_mlp(x_n2)` | Same shape | **RESIDUAL 2** — add MLP output |

**Bug fix detail:** The original code did `x + channel_mlp(ssm_out)`, which skips the SSM residual. The correct pattern (from Mamba/Transformer literature) is **two separate residual connections**: one for the spatial mixing (SSM) and one for the channel mixing (MLP).

---

## 6. VisionMambaEncoderStage

```python
for blk in self.blocks:
    x = blk(x)
return x
```

Simply stacks `depth` VSSBlocks sequentially. The final output is used as a **skip connection** in the decoder. All blocks operate at the same resolution — downsampling happens *between* stages via PatchMerge.

---

## 7. FusionBlock

### Core math:
```
scores = MLP( [F_ct; F_mr] )          # (B, 2, H, W)
weights = softmax(scores, dim=1)       # sum to 1 along modality axis
F_fused = w_ct * F_ct + w_mr * F_mr   # weighted combination
```

| Line | Purpose |
|---|---|
| `torch.cat([f_ct, f_mr], dim=1)` | Concatenate along channel axis → `(B, 2C, H, W)` |
| `Conv2d(2*dim, dim, 1)` | Reduce concatenated features by half (1×1 conv = per-pixel MLP) |
| `Conv2d(dim, 2, 1)` | Produce exactly 2 scores: one for CT, one for MRI |
| `F.softmax(scores, dim=1)` | Normalize to [0,1] where `w_ct + w_mr = 1` at each pixel |
| `w_ct * f_ct + w_mr * f_mr` | Weighted fusion — the network *learns* where to trust CT vs MRI |

**Why softmax > sigmoid?** A sigmoid gate `g * CT + (1-g) * MRI` can saturate to 0 or 1 during training (vanishing gradients). Softmax over 2 classes always has non-zero gradients and naturally sums to 1.

---

## 8. MambaFusionNet (Full Network)

### Constructor logic:

| Variable | Default | Meaning |
|---|---|---|
| `dims` | `[96, 192, 384, 768]` | Channel count at each of the 4 encoder stages |
| `depths` | `(2, 2, 2, 2)` | Number of VSSBlocks per stage |

The constructor builds:
- **2 patch embeddings** (one per modality) — CT and MRI get independent initial projections
- **4 encoder stages × 2 modalities** — each modality has its own encoder path (no weight sharing)
- **3 patch merge layers × 2** — downsample between stages 1→2, 2→3, 3→4
- **4 fusion blocks** — one per scale, each with independent learned weights
- **3 decoder levels** — each UpBlock + skip concat + conv
- **2 final upsamples** — to go from `H/patch_size` back to `H`

### Forward pass flow:

```
Encoding:
  Stage 0: (B, 96, 64, 64)   → fuse → skip0, then merge
  Stage 1: (B, 192, 32, 32)  → fuse → skip1, then merge
  Stage 2: (B, 384, 16, 16)  → fuse → skip2, then merge
  Stage 3: (B, 768, 8, 8)    → fuse → bottleneck

Decoding:
  Up from 8→16, cat skip2 → conv
  Up from 16→32, cat skip1 → conv
  Up from 32→64, cat skip0 → conv
  Final up 64→128→256
  1×1 conv → (B, 1, 256, 256)
```

---

## 9. Loss Functions

### `high_pass(x)` — Laplacian edge detector
The kernel `[[0,-1,0],[-1,4,-1],[0,-1,0]]` computes `4*center - sum(neighbors)`. This is zero in smooth regions and large at edges.

### `low_pass(x, k=7)` — Box blur
Averages a 7×7 neighborhood. This removes edges and keeps smooth structure.

### `fft_mag(x)` — Frequency spectrum
`torch.fft.fft2` computes the 2D Fourier transform. `torch.abs()` gives the magnitude (how much of each frequency is present). We ignore phase.

### `ssim_loss(x, y)`
SSIM compares **luminance** (means), **contrast** (variances), and **structure** (correlation). The formula:

```
SSIM = (2μxμy + C1)(2σxy + C2) / (μx² + μy² + C1)(σx² + σy² + C2)
```

We use `avg_pool2d` as a sliding window to compute local statistics. `C1, C2` are small constants to avoid division by zero. The loss is `1 - SSIM` so that minimizing it maximizes similarity.

### `fusion_loss()` — Combined objective

| Term | Formula | What it enforces |
|---|---|---|
| `L_hf` | `L1(laplacian(fused), laplacian(CT))` | Fused edges should match CT edges |
| `L_ssim` | `1 - SSIM(blur(fused), blur(MRI))` | Fused smooth regions should match MRI texture |
| `L_grad` | `L1(|∇fused|, max(|∇CT|, |∇MRI|))` | Preserve the strongest gradient from either modality |
| `L_fft` | `L1(FFT(fused), avg(FFT(CT), FFT(MRI)))` | Overall spectrum should be between CT and MRI |
| `L_roi` | `L1(mask*fused, mask*MRI)` | In tumor/ROI regions, match MRI intensity |
| `L_fsim` | `1 - avg(FSIM(fused, CT), FSIM(fused, MRI))` | Structural phase and gradient similarity against both sources |

**Why this combination?** A single global L1 loss (e.g., `L1(fused, CT)`) forces the output to literally "become CT", discarding MRI's soft-tissue information. By splitting into frequency bands, we can assign different targets to different parts of the spectrum.

---

## 10. Training Loop

| Line | Purpose |
|---|---|
| `ct_n = normalize_ct(ct_batch)` | Normalize **outside** the model — no double normalization |
| `fused, _ = model(ct_n, mr_n)` | Forward pass returns fused image + weight maps |
| `fusion_loss(fused, ct_n, mr_n)` | Compute all loss terms using *normalized* references |
| `optimizer.zero_grad()` | Clear gradients from previous step |
| `loss.backward()` | Backpropagate through entire network + loss |
| `optimizer.step()` | Update weights with AdamW |

---

## 11. Research Papers

| Component | Paper | Year | Key Idea |
|---|---|---|---|
| VMamba / SS2D | Liu et al., "VMamba: Visual State Space Model" | NeurIPS 2024 | 4-direction 2D selective scan for vision |
| U-Mamba | Ma et al., "U-Mamba" | 2024 | U-Net with Mamba encoder blocks |
| UM-Mamba | Xie et al. | 2025 | Dual Mamba encoder for CT-MRI fusion in RT |
| Softmax fusion | CDDFuse (Zhao et al.) | ICCV 2023 | Dual-branch with attention fusion, frequency decomposition |
| PixelShuffle | Shi et al., "Sub-Pixel CNN" | CVPR 2016 | Learned upsampling via channel-to-space rearrangement |
| Frequency loss | IFCNN (Zhang et al.); Focal Frequency Loss (Jiang et al.) | 2020/2021 | Frequency-band-specific supervision for fusion/generation |
| Gradient loss | FusionGAN (Ma et al.); RFN-Nest (Li et al.) | 2019/2021 | Gradient-based structural preservation |
| Mamba SSM | Gu & Dao, "Mamba" | ICLR 2024 | Selective state-space model with input-dependent dynamics |

All components have clear published precedent. The novelty of this implementation is the specific **combination** — dual VMamba encoders + per-scale softmax fusion + frequency-decomposed losses — which is not found in a single existing paper.
