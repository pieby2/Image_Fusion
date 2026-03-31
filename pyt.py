"""
pyt.py – CT-MRI Fusion Network using Vision-Mamba (VMamba) Style Encoder
=========================================================================

A fully corrected, multi-scale U-shaped fusion network that:
  • Uses VMamba-style VSSBlocks (stub – replace internals with real SS2D)
  • Fuses CT and MRI with learned softmax-attention weights (no hard gate)
  • Decodes back to full resolution with PixelShuffle upsampling
  • Trains with frequency-aware, gradient, and region losses

All critical bugs from the original sketch have been fixed:
  1. Full-resolution decoder (4 upsample stages for patch_size=16)
  2. Correct channel dimensions after skip concatenation
  3. Separate FusionBlock instances per scale
  4. Proper two-step residual in VSSBlock (SSM + FFN)
  5. Normalization lives outside the model (no double-norm)
  6. Multi-scale encoder with downsampling between stages
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import piq
except ImportError:
    piq = None


# ============================================================================
# Section 1 – Utility helpers
# ============================================================================

def normalize_ct(x, window=(-80.0, 120.0)):
    """
    CT windowing: clamp Hounsfield Units to a clinical window
    and rescale to [0, 1].

    Parameters
    ----------
    x : Tensor (B, 1, H, W)   – raw CT slice in HU
    window : tuple (lo, hi)    – HU range to keep

    Returns
    -------
    Tensor (B, 1, H, W) in [0, 1]
    """
    lo, hi = window
    x = torch.clamp(x, lo, hi)
    x = (x - lo) / (hi - lo)
    return x


def normalize_mri(x, eps=1e-6):
    """
    Per-volume min-max normalization for MRI (arbitrary intensity scale).

    Parameters
    ----------
    x : Tensor (B, 1, H, W)
    eps : float – small constant to avoid division by zero

    Returns
    -------
    Tensor (B, 1, H, W) in [0, 1]
    """
    b = x.view(x.size(0), -1)                                  # (B, H*W)
    minv = b.min(dim=1, keepdim=True)[0].view(-1, 1, 1, 1)     # per-sample min
    maxv = b.max(dim=1, keepdim=True)[0].view(-1, 1, 1, 1)     # per-sample max
    x = (x - minv) / (maxv - minv + eps)
    return x


# ============================================================================
# Section 2 – Building blocks
# ============================================================================

class PatchEmbed(nn.Module):
    """
    Turn an image into a grid of patch tokens using a strided convolution.
    Input  : (B, C_in, H, W)
    Output : (B, embed_dim, H/patch_size, W/patch_size)
    """
    def __init__(self, in_ch=1, embed_dim=96, patch_size=4):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, embed_dim, kernel_size=patch_size,
                              stride=patch_size)

    def forward(self, x):
        return self.proj(x)


class PatchMerge(nn.Module):
    """
    Downsample spatial resolution by 2× and double the channel count,
    analogous to Swin Transformer / VMamba patch-merging layers.

    Input  : (B, C, H, W)
    Output : (B, 2*C, H/2, W/2)
    """
    def __init__(self, dim):
        super().__init__()
        self.reduction = nn.Conv2d(dim, 2 * dim, kernel_size=2, stride=2)
        self.norm = nn.LayerNorm(2 * dim)

    def forward(self, x):
        x = self.reduction(x)                                     # (B, 2C, H/2, W/2)
        B, C, H, W = x.shape
        x = self.norm(x.flatten(2).transpose(1, 2))               # (B, HW, 2C)
        x = x.transpose(1, 2).view(B, C, H, W)                   # back to conv shape
        return x


class UpBlock(nn.Module):
    """
    Upsample 2× with PixelShuffle for sharper edges than bilinear.
    Conv → PixelShuffle → GELU → Conv → GELU
    """
    def __init__(self, in_ch, out_ch, scale=2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch * (scale ** 2), kernel_size=3, padding=1),
            nn.PixelShuffle(scale),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.GELU(),
        )

    def forward(self, x):
        return self.conv(x)


# ============================================================================
# Section 3 – Vision-Mamba encoder components
# ============================================================================

class VSSBlock(nn.Module):
    """
    Visual State-Space Block (VMamba-style stub).

    What happens here:
      1. LayerNorm over the channel dimension
      2. Depthwise conv as a placeholder for the real SS2D selective scan
      3. Residual connection for the SSM branch
      4. Channel MLP (expand 4×, GELU, project back) with its own residual

    >>> To upgrade: replace self.dwconv with a real SS2D module from
    >>> MzeroMiko/VMamba that runs 4-direction selective scans.
    """
    def __init__(self, dim, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.dropout = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(dim)
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(dim, dim * 4, 1),
            nn.GELU(),
            nn.Conv2d(dim * 4, dim, 1),
        )

    def _to_conv(self, x_flat, B, C, H, W):
        """Reshape (B, HW, C) → (B, C, H, W)."""
        return x_flat.transpose(1, 2).view(B, C, H, W)

    def forward(self, x):
        B, C, H, W = x.shape

        # ---- SSM branch with residual ----
        x_norm = self.norm1(x.flatten(2).transpose(1, 2))            # (B, HW, C)
        x_norm = self._to_conv(x_norm, B, C, H, W)                  # (B, C, H, W)
        ssm_out = self.dwconv(x_norm)                                # placeholder SS2D
        x = x + self.dropout(ssm_out)                                # residual 1

        # ---- Channel MLP branch with residual ----
        x_norm2 = self.norm2(x.flatten(2).transpose(1, 2))
        x_norm2 = self._to_conv(x_norm2, B, C, H, W)
        x = x + self.dropout(self.channel_mlp(x_norm2))             # residual 2

        return x


class VisionMambaEncoderStage(nn.Module):
    """
    One resolution stage: stack `depth` VSSBlocks, all at the same
    spatial resolution.  Returns (output, skip) where skip is the
    output of the LAST block (used by the decoder).
    """
    def __init__(self, dim, depth=2, dropout=0.0):
        super().__init__()
        self.blocks = nn.ModuleList(
            [VSSBlock(dim, dropout=dropout) for _ in range(depth)]
        )

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return x                        # skip = stage output at this resolution


# ============================================================================
# Section 4 – Attention-style fusion
# ============================================================================

class FusionBlock(nn.Module):
    """
    Fuse two feature maps (CT, MRI) with learned softmax attention weights.

    F_fused = w_ct * F_ct + w_mr * F_mr

    where [w_ct, w_mr] = softmax( MLP( [F_ct; F_mr] ) )  per spatial location.
    This avoids the 0/1 saturation collapse of a plain sigmoid gate.
    """
    def __init__(self, dim):
        super().__init__()
        self.score_mlp = nn.Sequential(
            nn.Conv2d(2 * dim, dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(dim, 2, kernel_size=1),       # one score per modality
        )

    def forward(self, f_ct, f_mr):
        concat = torch.cat([f_ct, f_mr], dim=1)     # (B, 2C, H, W)
        scores = self.score_mlp(concat)              # (B, 2, H, W)
        weights = F.softmax(scores, dim=1)           # softmax over modality axis

        w_ct = weights[:, 0:1, ...]                  # (B, 1, H, W)
        w_mr = weights[:, 1:2, ...]
        f_fused = w_ct * f_ct + w_mr * f_mr          # weighted combination
        return f_fused, (w_ct, w_mr)


# ============================================================================
# Section 5 – Full multi-scale fusion network
# ============================================================================

class MambaFusionNet(nn.Module):
    """
    Dual-encoder, U-shaped CT-MRI fusion network.

    Architecture overview (patch_size=4, 4 encoder stages):
    ┌──────────────────────────────────────────────────────┐
    │ Input (B,1,H,W) ─► PatchEmbed ─► (B, D, H/4, W/4)  │
    │                                                      │
    │ Stage 1  dim=D      H/4      ──► skip1 ──┐          │
    │ PatchMerge ↓                              │          │
    │ Stage 2  dim=2D     H/8      ──► skip2 ──┤          │
    │ PatchMerge ↓                              │          │
    │ Stage 3  dim=4D     H/16     ──► skip3 ──┤          │
    │ PatchMerge ↓                              │          │
    │ Stage 4  dim=8D     H/32     ◄── bottleneck          │
    │                                           │          │
    │ Decoder:  up4 → cat(skip3) → up3 →        │          │
    │           cat(skip2) → up2 → cat(skip1) → │          │
    │           up1 → out_conv → (B,1,H,W)      │          │
    └──────────────────────────────────────────────────────┘

    Fusion happens at EVERY scale via separate FusionBlock instances.
    Normalization is assumed to happen OUTSIDE the model.
    """
    def __init__(self, in_ch=1, embed_dim=96, patch_size=4, depths=(2, 2, 2, 2)):
        super().__init__()
        self.patch_size = patch_size
        dims = [embed_dim * (2 ** i) for i in range(len(depths))]
        # dims = [96, 192, 384, 768] by default

        # ---- Patch embedding (one per modality) ----
        self.patch_embed_ct = PatchEmbed(in_ch, embed_dim, patch_size)
        self.patch_embed_mr = PatchEmbed(in_ch, embed_dim, patch_size)

        # ---- Encoder stages (one per modality) ----
        self.stages_ct = nn.ModuleList()
        self.stages_mr = nn.ModuleList()
        self.merges_ct = nn.ModuleList()
        self.merges_mr = nn.ModuleList()

        for i, (dim, depth) in enumerate(zip(dims, depths)):
            self.stages_ct.append(VisionMambaEncoderStage(dim, depth))
            self.stages_mr.append(VisionMambaEncoderStage(dim, depth))
            if i < len(depths) - 1:                        # no merge after last stage
                self.merges_ct.append(PatchMerge(dim))
                self.merges_mr.append(PatchMerge(dim))

        # ---- Fusion blocks (one per scale) ----
        self.fusions = nn.ModuleList([FusionBlock(d) for d in dims])

        # ---- Decoder (upsample stages) ----
        # Each decoder level: UpBlock + conv that digests the skip concatenation
        self.ups = nn.ModuleList()
        self.dec_convs = nn.ModuleList()

        for i in range(len(dims) - 1, 0, -1):
            up_in  = dims[i]
            up_out = dims[i - 1]
            self.ups.append(UpBlock(up_in, up_out, scale=2))
            # after cat with skip: up_out + dims[i-1] = 2 * dims[i-1]
            self.dec_convs.append(nn.Sequential(
                nn.Conv2d(up_out + dims[i - 1], up_out, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(up_out, up_out, 3, padding=1),
                nn.GELU(),
            ))

        # ---- Final upsample from H/patch_size back to H ----
        # patch_size=4 → one more 4× upsample (two 2× stages)
        self.final_up = nn.Sequential(
            UpBlock(dims[0], dims[0] // 2, scale=2),
            UpBlock(dims[0] // 2, dims[0] // 4, scale=2),
        )
        self.out_conv = nn.Conv2d(dims[0] // 4, 1, kernel_size=1)

    def forward(self, ct, mr):
        """
        Parameters
        ----------
        ct, mr : Tensor (B, 1, H, W)  – ALREADY NORMALIZED to [0, 1]

        Returns
        -------
        fused : Tensor (B, 1, H, W)
        info  : dict with per-scale fusion weights for visualization
        """
        # ---- Patch embed ----
        x_ct = self.patch_embed_ct(ct)          # (B, D, H/ps, W/ps)
        x_mr = self.patch_embed_mr(mr)

        # ---- Encode both modalities, collecting per-scale skips ----
        skips_fused = []
        weight_info = {}

        for i in range(len(self.stages_ct)):
            x_ct = self.stages_ct[i](x_ct)
            x_mr = self.stages_mr[i](x_mr)

            # fuse at this scale
            f, (w_ct, w_mr) = self.fusions[i](x_ct, x_mr)
            weight_info[f"stage{i}_w_ct"] = w_ct
            weight_info[f"stage{i}_w_mr"] = w_mr

            if i < len(self.stages_ct) - 1:
                skips_fused.append(f)            # save skip for decoder
                x_ct = self.merges_ct[i](x_ct)  # downsample for next stage
                x_mr = self.merges_mr[i](x_mr)
            else:
                bottleneck = f                   # deepest level

        # ---- Decode (bottom-up) ----
        x = bottleneck
        for idx, (up, dec_conv) in enumerate(zip(self.ups, self.dec_convs)):
            x = up(x)                                     # 2× upsample
            skip = skips_fused[-(idx + 1)]                 # matching skip
            # safety: match spatial dims (off-by-one from odd input sizes)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:],
                                  mode='bilinear', align_corners=False)
            x = torch.cat([x, skip], dim=1)                # concat skip
            x = dec_conv(x)                                 # fuse channels

        # ---- Final upsample to original resolution ----
        x = self.final_up(x)
        # one last spatial alignment to input size
        if x.shape[-2:] != ct.shape[-2:]:
            x = F.interpolate(x, size=ct.shape[-2:],
                              mode='bilinear', align_corners=False)
        fused = self.out_conv(x)                            # (B, 1, H, W)

        return fused, weight_info


# ============================================================================
# Section 6 – Loss functions
# ============================================================================

def high_pass(x):
    """
    Laplacian high-pass filter – extracts edges and fine detail.
    Kernel:  [[ 0, -1,  0],
              [-1,  4, -1],
              [ 0, -1,  0]]
    """
    kernel = torch.tensor([[0, -1, 0],
                           [-1, 4, -1],
                           [0, -1, 0]],
                          dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    return F.conv2d(x, kernel, padding=1)


def low_pass(x, k=7):
    """Box-blur low-pass filter (k×k averaging kernel)."""
    kernel = torch.ones(1, 1, k, k, device=x.device, dtype=x.dtype) / (k * k)
    return F.conv2d(x, kernel, padding=k // 2)


def fft_mag(x):
    """2-D FFT magnitude spectrum of a single-channel image batch."""
    spectrum = torch.fft.fft2(x.squeeze(1))       # (B, H, W) complex
    return torch.abs(spectrum).unsqueeze(1)        # (B, 1, H, W) real


def ssim_loss(x, y, window_size=11):
    """
    Simplified structural similarity loss:  L = 1 - mean(SSIM_map).
    Uses avg-pool as a uniform window.  For production quality, use
    a Gaussian window or the pytorch-msssim library.
    """
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    pad = window_size // 2

    mu_x  = F.avg_pool2d(x, window_size, stride=1, padding=pad)
    mu_y  = F.avg_pool2d(y, window_size, stride=1, padding=pad)

    mu_x2  = mu_x * mu_x
    mu_y2  = mu_y * mu_y
    mu_xy  = mu_x * mu_y

    sigma_x2 = F.avg_pool2d(x * x, window_size, stride=1, padding=pad) - mu_x2
    sigma_y2 = F.avg_pool2d(y * y, window_size, stride=1, padding=pad) - mu_y2
    sigma_xy = F.avg_pool2d(x * y, window_size, stride=1, padding=pad) - mu_xy

    # clamp to avoid negative variance from numerical errors
    sigma_x2 = torch.clamp(sigma_x2, min=0.0)
    sigma_y2 = torch.clamp(sigma_y2, min=0.0)

    numerator   = (2 * mu_xy + C1) * (2 * sigma_xy + C2)
    denominator = (mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2)
    ssim_map    = numerator / (denominator + 1e-8)

    return 1.0 - ssim_map.mean()


def fusion_loss(I_fused, I_ct, I_mr, roi_mask=None,
                lambda_hf=1.0, lambda_ssim=1.0,
                lambda_grad=1.0, lambda_fft=0.1, lambda_roi=1.0, lambda_fsim=0.0):
    """
    Multi-term fusion loss that avoids forcing the output to "become CT".
    Now optionally includes FSIM if the 'piq' library is installed and lambda_fsim > 0.

    Terms
    -----
    L_hf   : high-frequency L1  (fused edges ≈ CT edges)
    L_ssim : low-frequency SSIM (fused soft tissue ≈ MRI contrast)
    L_grad : gradient max-edge  (preserve strongest edges from either modality)
    L_fft  : FFT magnitude L1   (match overall spectrum to mean of CT+MRI)
    L_roi  : optional ROI L1    (fused ROI intensity ≈ MRI in ROI)

    All inputs must be (B, 1, H, W) and already normalized to [0, 1].
    """

    # ---- High-frequency: fused edges should match CT ----
    hf_fused = high_pass(I_fused)
    hf_ct    = high_pass(I_ct)
    L_hf     = F.l1_loss(hf_fused, hf_ct)

    # ---- Low-frequency: fused smooth regions should match MRI ----
    lf_fused = low_pass(I_fused)
    lf_mr    = low_pass(I_mr)
    L_ssim   = ssim_loss(lf_fused, lf_mr)

    # ---- Gradient max-edge preservation ----
    def grad_xy(img):
        gx = img[:, :, :, 1:] - img[:, :, :, :-1]      # horizontal diff
        gy = img[:, :, 1:, :] - img[:, :, :-1, :]       # vertical diff
        return gx, gy

    gx_f, gy_f   = grad_xy(I_fused)
    gx_ct, gy_ct = grad_xy(I_ct)
    gx_mr, gy_mr = grad_xy(I_mr)

    gx_max = torch.max(gx_ct.abs(), gx_mr.abs())
    gy_max = torch.max(gy_ct.abs(), gy_mr.abs())
    L_grad = F.l1_loss(gx_f.abs(), gx_max) + F.l1_loss(gy_f.abs(), gy_max)

    # ---- FFT magnitude: match mean spectrum of both inputs ----
    fft_f  = fft_mag(I_fused)
    fft_ct = fft_mag(I_ct)
    fft_mr = fft_mag(I_mr)
    L_fft  = F.l1_loss(fft_f, (fft_ct + fft_mr) / 2.0)

    # ---- Optional ROI loss ----
    L_roi = torch.tensor(0.0, device=I_fused.device)
    if roi_mask is not None:
        L_roi = F.l1_loss(roi_mask * I_fused, roi_mask * I_mr)

    # ---- Optional FSIM loss ----
    L_fsim = torch.tensor(0.0, device=I_fused.device)
    if piq is not None and lambda_fsim > 0.0:
        # FSIM returns a measure near 1.0 for perfect structural similarity
        # We calculate structural fidelity against BOTH sources and take the average
        # (Using chromatic=False since CT and MRI are 1-channel grayscale images)
        L_fsim_ct = 1.0 - piq.fsim(I_fused, I_ct, data_range=1.0, chromatic=False)
        L_fsim_mr = 1.0 - piq.fsim(I_fused, I_mr, data_range=1.0, chromatic=False)
        L_fsim = (L_fsim_ct + L_fsim_mr) / 2.0

    total = (lambda_hf   * L_hf   +
             lambda_ssim * L_ssim +
             lambda_grad * L_grad +
             lambda_fft  * L_fft  +
             lambda_roi  * L_roi  +
             lambda_fsim * L_fsim)

    loss_dict = {
        "L_hf":    L_hf.item(),
        "L_ssim":  L_ssim.item(),
        "L_grad":  L_grad.item(),
        "L_fft":   L_fft.item(),
        "L_roi":   L_roi.item(),
        "L_fsim":  L_fsim.item(),
        "L_total": total.item(),
    }
    return total, loss_dict


# ============================================================================
# Section 7 – Training loop (minimal example)
# ============================================================================

def train_one_epoch(model, loader, optimizer, device="cuda"):
    """
    One training epoch over paired CT-MRI slices.

    Expected loader yields: (ct_batch, mr_batch, roi_mask_or_None)
    """
    model.train()
    epoch_logs = []

    for ct_batch, mr_batch, roi_mask in loader:
        ct_batch = ct_batch.to(device)
        mr_batch = mr_batch.to(device)
        roi_mask = roi_mask.to(device) if roi_mask is not None else None

        # Normalize BEFORE the model (model expects [0,1] inputs)
        ct_n = normalize_ct(ct_batch)
        mr_n = normalize_mri(mr_batch)

        fused, _ = model(ct_n, mr_n)

        loss, logs = fusion_loss(fused, ct_n, mr_n, roi_mask=roi_mask)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_logs.append(logs)

    return epoch_logs


# ============================================================================
# Section 8 – Quick self-test with random data
# ============================================================================

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on: {device}")

    model = MambaFusionNet(
        in_ch=1,
        embed_dim=96,
        patch_size=4,
        depths=(2, 2, 2, 2),
    ).to(device)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    # Dummy forward pass
    B, H, W = 2, 256, 256
    ct = torch.randn(B, 1, H, W, device=device)
    mr = torch.randn(B, 1, H, W, device=device)

    ct_n = normalize_ct(ct)
    mr_n = normalize_mri(mr)

    fused, weights = model(ct_n, mr_n)
    print(f"Input shape:  {ct.shape}")
    print(f"Output shape: {fused.shape}")

    # Test loss (with FSIM enabled)
    loss, logs = fusion_loss(fused, ct_n, mr_n, lambda_fsim=0.5)
    print(f"Loss breakdown: {logs}")
    print("✓ Self-test passed – no crashes.")
