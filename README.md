# Self-Supervised Seismic Event Detection and Phase Picking Across STEAD and INSTANCE

**Author:** Muhammad Atif Ahmed (`CS116/2026`)  
**Course:** Deep Learning (Graduate) — Department of Computer & Information Systems Engineering, NED University of Engineering & Technology  

## Overview

This repository implements a controlled cross-dataset evaluation of **self-supervised waveform pretraining** and **low-rank adaptation (`LoRA`)** for joint single-station earthquake detection and P/S arrival-time phase picking:

1. **Compact Bidirectional Selective State-Space Architecture (`SeisSSM`):** Combines a multi-scale 1D convolutional stem (`6000 -> 3000 -> 750 -> 375` samples), a stack of bidirectional Mamba-style Selective State-Space (`S6`) blocks computed via exact $O(\log L)$ parallel associative scan on GPU, a skip-connected temporal U-decoder producing `100 Hz` sample-level `[Noise, P, S]` probabilities, and an attentive + max-pooled earthquake detection head.
2. **STEAD-Only Masked Waveform Pretraining (`SSL`):** Masks `35%` of each 60-second waveform in contiguous 1.0-second spans using **only** `STEAD` training waveforms (ignoring all event and pick labels and withholding `INSTANCE` completely).
3. **Controlled Baselines & Label-Budget Ablations (`10%`, `25%`, `100%`):** Compares `SeisSSM` (`376.9K` params, Scratch vs. SSL), a shared-stem dilated convolutional baseline (`SeisCNN`, `253.6K` params, Scratch vs. SSL), and a supervised 1D U-Net baseline (`PhaseNetBaseline`, `451.6K` params) on identical event-disjoint `STEAD_10K` splits.
4. **Experiment 1 — Strict Zero-Shot Transfer (`STEAD -> INSTANCE`):** Evaluates unadapted models on 120-second Italian `INSTANCE` waveforms in overlapping 60-second Hann-blended windows (`0–60 s`, `30–90 s`, `60–120 s`) without using ground-truth pick times to crop windows.
5. **Experiment 2 — Few-Shot `LoRA` vs. Full Fine-Tuning (`1%`, `5%`, `10%`):** Compares rank-8 `LoRA` adapters (`51.4K` trainable params = `12.21%`) against full fine-tuning (`376.9K` params) across `25`, `124`, and `244` station- and event-disjoint `INSTANCE` adaptation traces (`4`, `18`, and `32` earthquakes): Full FT leads at `1%`, ties at `5%`, and `LoRA` matches or modestly exceeds Full FT at `10%` (with overlapping 95% CIs), cutting cross-domain $P$ MAE by `>2x` relative to the strongest 10K zero-shot baselines.

## Repository Structure

```text
├── demo_app.py                          # Interactive Streamlit Web App (Live Inference, BiSSM Attention, Benchmarks)
├── Launch_Web_App.bat                   # One-click Windows launcher for the Interactive Web App
├── demo_samples/
│   └── heldout_test_waveforms.npz       # 11 real held-out STEAD (60s) & INSTANCE (120s) test waveforms
├── notebooks/
│   ├── Seismic_SSL_SSM_LoRA_Complete_Colab.ipynb   # Self-contained Google Colab T4 GPU notebook
│   └── Seismic_SSL_SSM_LoRA_Executed_Colab.ipynb   # Executed Colab notebook with preserved logs & plots
├── src/
│   ├── models.py                        # SeisSSM (parallel-scan S6), SeisCNN, PhaseNetBaseline, SSL, LoRA
│   ├── data_utils.py                    # Per-trace normalization, Gaussian targets, disjoint splitters
│   ├── train_eval.py                    # Multi-task loss, SSL pretraining, 120s sliding-window eval, CIs
│   └── generate_architecture_diagrams.py# High-DPI schematic architecture generator
├── checkpoints/                         # 12 trained PyTorch (.pt) checkpoints (STEAD & INSTANCE LoRA)
├── results/                             # Exported CSV/JSON metrics, split manifests, and 300-DPI figures
├── run_experiments.py                   # Standalone CLI training & evaluation entry point
└── requirements.txt                     # Python package dependencies
```

## Quick Start 1 — Interactive Web App (No Retraining / Runs on Local CPU or GPU)

Double-click **`Launch_Web_App.bat`** on Windows (or run from terminal):

```bash
python -m venv .venv
.venv/Scripts/pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
.venv/Scripts/streamlit run demo_app.py
```

This opens the **SeisSSM & LoRA Interactive Seismic Workbench** in your browser (`http://localhost:8501`), allowing you to:
- Select held-out `STEAD_10K` (`60 s`) and `INSTANCE` (`120 s` unseen Italian station) test traces—or upload any custom `.npy` / `.npz` / `.csv` 3-component `100 Hz` waveform.
- Switch live across trained `.pt` checkpoints (`SeisSSM+SSL`, `SeisSSM+LoRA`, `SeisCNN`, `PhaseNet-Scratch`), zoom into `10 ms` arrival probabilities, and inspect internal `BiSSM` temporal attention heatmaps.

## Quick Start 2 — Full Reproduction in Google Colab (T4 GPU)

1. Open `notebooks/Seismic_SSL_SSM_LoRA_Complete_Colab.ipynb` in Google Colab with a **T4 GPU** runtime.
2. Place `STEAD_10K.zip` in `/content/` or `/content/drive/MyDrive/Seismic_Project/STEAD_10K.zip`.
3. Select **Runtime → Run all**. The notebook audits splits, downloads the external `INSTANCE` chunk via SeisBench, runs SSL pretraining, executes all STEAD and INSTANCE LoRA experiments, and exports `final_colab_results.zip`.

## Quick Start (Local CLI)

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt
.venv/Scripts/python run_experiments.py --stead-dir path/to/STEAD_10K --out-dir outputs
```
