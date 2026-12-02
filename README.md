# VHP-Operator: Variational Helmholtz Physics Operator for Physiological Waveform Inversion

[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

Reproducibility code and evaluation pipeline for **VHP-Operator**, a glass-box variational physics-informed operator learning framework for cross-regime cardiorespiratory waveform inversion from multi-channel PPG/ECG modulation signals.

---

## Overview

Closed-box deep neural sequence models (`1D-ResNet`, `1D U-Net`, `BiLSTM-Attn`) violate underlying damped harmonic cardiorespiratory passivity constraints on > 91% of clinical test windows, while static Physics-Informed Neural Networks (`FixedODEPINN`) fail to adapt when heart-rate and respiratory eigenfrequencies shift across clinical regimes (such as adult atrial fibrillation or neonatal tachypnea).

**`VariationalHelmholtzOperator`** (`34,169` trainable parameters) introduces:
- Quality-gated tri-modal cardiorespiratory modulation fusion (`u_BW` baseline wander, `u_AM` amplitude modulation, `u_FM` frequency modulation)
- Variational spectral inference (`var_encoder`, `mu_head`, `logvar_head`) estimating subject-specific natural frequency $\omega_0$ and damping factor $\zeta$
- Continuous Helmholtz resolvent inversion enforcing **0.0% Sobolev passivity violations** across both in-distribution and zero-shot cross-regime transfers.

---

## Evaluation Suite (107 ICU/NICU Subjects, 2,996 Windows)

| Clinical Cohort / Regime | Subjects ($N$) | 16s Windows | Mean $\omega_0$ (rad/s) | Evaluation Protocol |
| :--- | :---: | :---: | :---: | :--- |
| **BIDMC Adult ICU (Sinus Rhythm)** | 53 | 1,484 | $1.84 \pm 0.32$ | 5-Fold Subject-Disjoint GroupCV |
| **MIMIC PERform Adult ICU (Atrial Fibrillation)** | 14 | 392 | $2.33 \pm 0.73$ | Zero-Shot Arrhythmia Transfer |
| **MIMIC PERform Neonate NICU** | 40 | 1,120 | $3.04 \pm 1.23$ | Zero-Shot Developmental Extrapolation |
| **Combined Multi-Regime Suite** | **107** | **2,996** | $2.35 \pm 1.00$ | 3-Seed $\times$ 5-Fold Subject-Clustered Evaluation |

### Verified Benchmark Summary (`main.ipynb`, Cell 13)

- **Physical Passivity Compliance (Sobolev Violation Rate):** `VariationalHelmholtzOperator` achieves **0.00% violations** across all three regimes vs. **98.58% / 97.96% / 95.68%** for `1D-ResNet` and **99.12% / 98.55% / 96.46%** for `1D U-Net`.
- **Subject-Clustered Zero-Shot Arrhythmia (`N=14`, BH-FDR Wilcoxon):** Cuts respiratory-rate $\text{MAE}_{RR}$ by **-0.67 bpm** vs. `1D-ResNet` ($q = 0.035$), **-0.75 bpm** vs. `1D U-Net` ($q = 0.014$), **-0.84 bpm** vs. `BiLSTM-Attn` ($q = 0.032$), and **-9.80 bpm** vs. Welch Peak ($q = 0.005$).
- **Motion Artifact Robustness (`-10 dB` SNR):** `VHP-Operator` maintains `3.136` bpm MAE with **0% physics violations**, whereas `1D U-Net` degrades to `6.478` bpm with 100% physics violations.
- **Clinical Error Grid Safety (All 107 Subjects):** 45.13% Zone A accurate, **7.38% Zone D failure-to-detect** (vs. **15.62%** for `1D-ResNet`), **0.0% Zone E**.

---

## Repository Contents

- `main.ipynb` - End-to-end 17-cell pipeline: `.mat` cohort ingestion & integrity verification, tri-modal demodulation, baseline + VHP architectures, 3-seed $\times$ 5-fold GroupCV training, and subject-clustered Wilcoxon + BH-FDR tables.
- `requirements.txt` - Python dependencies.
- `LICENSE` - MIT License.

---

## Usage

```bash
git clone https://github.com/ahkharsha/VHP-Operator.git
cd VHP-Operator
pip install -r requirements.txt
```

Open `main.ipynb` in JupyterLab or Google Colab (`T4/A100` recommended for 3-seed $\times$ 5-fold training).

---

## License

Released under the [MIT License](./LICENSE).
