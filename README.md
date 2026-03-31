# Vision-Mamba Based CT-MRI Multi-Scale Image Fusion

[![Project - Research](https://img.shields.io/badge/Project-Research-blue.svg)](https://github.com/pieby2/Image_Fusion)
[![Status - Accepted](https://img.shields.io/badge/Status-Accepted%20(To%20be%20Published)-green.svg)](https://github.com/pieby2/Image_Fusion)

A robust, multi-scale, dual-encoder architecture designed for unsupervised CT-MRI image fusion. This project evolution leverages Vision-Mamba (state-space model) based encoders to achieve high-fidelity, artifact-free medical image reconstruction.

## 📄 Project Status
> **Note:** This is a research project. The paper describing this architecture and the fusion results has been **accepted** but is currently **yet to be published**.

## 🚀 Key Features

- **Dual-Encoder Architecture:** Independent encoders for CT and MRI modalities to extract modality-specific features.
- **Vision-Mamba (VMamba) Encoders:** Uses hierarchical VMamba blocks with 4-direction 2D Selective Scans (SS2D) for linear-time spatial modeling.
- **Multi-Scale Fusion:** Learned softmax-attention fusion happens at every scale (hierarchical refinement).
- **Advanced Loss Function:** A frequency-aware loss that balances:
  - **Laplacian (High-frequency):** Preserves CT's bone/structural detail.
  - **SSIM/FSIM (Structural/Texture):** Preserves MRI's soft-tissue contrast and overall structure.
  - **Gradient Magnitude:** Preserves the sharpest edges from both sources.
  - **FFT Magnitude:** Ensures the frequency spectrum matches the expected average of inputs.
- **Learned Upsampling:** PixelShuffle decoders for sharp, clear reconstruction without interpolation artifacts.

## 🛠️ Architecture Overview

The system follows a U-shaped structure (inspired by U-Net) but swaps traditional convolutions for Vision-State-Space (VSS) blocks. The fusion block avoids hard-gating and instead learns per-pixel attention weights, ensuring the network decides which modality to trust for specific anatomical features.

## 📚 Research Citations & References

This implementation draws inspiration and technical foundations from the following research papers:

| Area | Reference |
|---|---|
| **Mamba / SSM** | Gu & Dao. *Mamba: Linear-Time Sequence Modeling with Selective State Spaces.* (ICLR 2024) |
| **VMamba / SS2D** | Liu et al. *VMamba: Visual State Space Model.* (NeurIPS 2024) |
| **U-Mamba** | Ma et al. *U-Mamba: Enhancing Long-range Dependency for Medical Image Segmentation.* (2024) |
| **Softmax Fusion** | Zhao et al. *CDDFuse: Correlation-Driven Dual-Branch Feature Decomposition for Multi-Modal Image Fusion.* (ICCV 2023) |
| **PixelShuffle** | Shi et al. *Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network.* (CVPR 2016) |
| **Frequency Loss** | Jiang et al. *Focal Frequency Loss pour Image Generation.* (CVPR 2021) / Zhang et al. *IFCNN.* (2020) |
| **FSIM Metric** | Zhang et al. *FSIM: A Feature Similarity Index for Image Quality Assessment.* (2011) |

## 📦 Requirements

- **PyTorch** >= 2.0
- **PIQ** (PyTorch Image Quality)
- **Log-Gabor Filter Support** (via PIQ for FSIM)

---
Developed as part of an ongoing medical imaging research project. For licensing or publication details, please contact the repository owner.
