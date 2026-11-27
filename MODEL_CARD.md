# Model Card — SeisSSM (`SeisBackbonePicker` + Masked SSL + Rank-8 LoRA)

## Model Summary
- **Architecture:** Multi-scale replicate-padded 1D convolutional stem (`3 -> 24 -> 32 -> 48 -> 64`, `6000 -> 375` tokens) + 3 Bidirectional Selective State-Space (`BiSSMBlock`, $d=64, N=16, E=2$) layers evaluated via exact $O(\log L)$ parallel associative scan + multi-scale skip U-decoder + attentive/max-pooled `EventHead` and $100\text{ Hz}$ `[Noise, P, S]` `PhaseHead`.
- **Author:** Muhammad Atif Ahmed (`CS116/2026`), NED University of Engineering & Technology.
- **Framework:** PyTorch `2.14.1+cu130` (Tesla T4 GPU).

## Included Trained Checkpoints (`checkpoints/`)

| Checkpoint File | Parameters (Trainable) | Size | Training Regime & Split | Headline Test Result |
|---|---:|---:|---|---|
| `ssl_ssm_encoder.pt` | `314K` (`314K`) | `1.24 MB` | 12-ep 35% 1s Masked SSL on STEAD train (`6,994` traces, no labels) | Masked MSE `0.01481` |
| `ssl_cnn_encoder.pt` | `191K` (`191K`) | `0.74 MB` | 12-ep 35% 1s Masked SSL on STEAD train (`6,994` traces, no labels) | Masked MSE `0.01502` |
| `ssm_ssl_100_best.pt` | `376,885` (`376,885`) | `1.55 MB` | SSL-initialized `SeisSSM` fine-tuned on 100% STEAD train | STEAD Det Acc `99.87%` (0 FN), P F1 `0.9731` (`0.068 s` MAE), S F1 `0.9593` (`0.109 s` MAE) |
| `ssm_scratch_100_best.pt` | `376,885` (`376,885`) | `1.55 MB` | Scratch `SeisSSM` trained on 100% STEAD train | STEAD P F1 `0.9773` (`0.062 s` MAE); Zero-Shot INSTANCE Det Acc `90.42%` (`0.9363` EQ F1) |
| `ssm_ssl_25_best.pt` | `376,885` (`376,885`) | `1.55 MB` | SSL-initialized `SeisSSM` on 25% (`1,751`) STEAD traces | STEAD Det F1 `0.9939`, S F1 `0.9493` |
| `ssm_scratch_25_best.pt` | `376,885` (`376,885`) | `1.55 MB` | Scratch `SeisSSM` on 25% (`1,751`) STEAD traces | STEAD Det F1 `0.9957`, P F1 `0.9455` |
| `ssm_ssl_10_best.pt` | `376,885` (`376,885`) | `1.55 MB` | SSL-initialized `SeisSSM` on 10% (`699`) STEAD traces | Zero-Shot INSTANCE P/S MAE `3.94 s / 3.21 s` (vs `11.83 s` scratch; P F1 `0.542` vs `0.561`) |
| `ssm_scratch_10_best.pt` | `376,885` (`376,885`) | `1.55 MB` | Scratch `SeisSSM` on 10% (`699`) STEAD traces | STEAD Det F1 `0.9882`, P F1 `0.9264` |
| `cnn_scratch_100_best.pt` | `253,621` (`253,621`) | `1.05 MB` | Shared-stem `SeisCNN` on 100% STEAD train | STEAD P F1 `0.9744` (`0.140 s` MAE); Zero-Shot INSTANCE P F1 `0.7861` |
| `cnn_ssl_100_best.pt` | `253,621` (`253,621`) | `1.05 MB` | SSL-initialized `SeisCNN` on 100% STEAD train | STEAD Det F1 `0.9986`, P F1 `0.9661` |
| `phasenet_scratch_100_best.pt` | `451,604` (`451,604`) | `1.83 MB` | Supervised 1D U-Net baseline on 100% STEAD train | STEAD Det F1 `0.9995`, P F1 `0.9729` (`0.167 s` MAE), S F1 `0.9673` |
| `instance_lora_10pct_best.pt` | `420,661` (`51,365`) | `1.75 MB` | Rank-8 LoRA (`12.21%` params) adapted on `244` INSTANCE traces (`32` quakes) | INSTANCE P F1 `0.7828` (`1.073 s` MAE), S F1 `0.7830` (`0.080 s` MedAE; overlaps 10% Full FT CI) |

## Intended Use & Limitations
- **Intended Use:** Academic research on seismic representation learning, cross-network domain adaptation, and historical waveform archive screening with human analyst review.
- **Experimental Caveats:** Single training seed (`SEED=42`) on `10K`-trace subsets; `STEAD` split is event-disjoint (stations shared); `INSTANCE` adaptation subsets contain `4`, `18`, and `32` earthquakes (`12.5%` prevalence); `12` primary `.pt` checkpoints are archived out of `19` total runs (`all 19` histories/metrics in `results/tables/`).
- **Out-of-Scope Use:** Not validated for real-time operational earthquake early warning (EEW), safety-critical automated alarms, or uncalibrated deployment on regional networks (including Pakistan) without local station validation.
