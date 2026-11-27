"""Training loops (SSL Masked Pretraining, Supervised Fine-Tuning, Few-Shot LoRA),
Overlapping 60 s Window Evaluator for 120 s INSTANCE records, Bootstrap 95% CIs,
and Hardware Latency/Memory Profiling.
"""
from __future__ import annotations
import copy
import time
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    f1_score,
)
from scipy.signal import find_peaks


def multitask_seismic_loss(
    event_logits: torch.Tensor,
    phase_logits: torch.Tensor,
    y_event: torch.Tensor,
    y_phase: torch.Tensor,
    valid_phase: torch.Tensor,
    arrival_weight: float = 50.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Imbalance-aware joint detection + masked temporal phase classification loss."""
    det_loss = F.binary_cross_entropy_with_logits(event_logits, y_event)
    log_probs = F.log_softmax(phase_logits, dim=1)
    per_sample_ce = -(y_phase * log_probs).sum(dim=1)  # (B, L)
    arrival_focus = y_phase[:, 1, :] + y_phase[:, 2, :]
    sample_weights = 1.0 + arrival_weight * arrival_focus
    per_trace_ce = (per_sample_ce * sample_weights).sum(dim=1) / sample_weights.sum(dim=1).clamp_min(1.0)
    phase_loss = (per_trace_ce * valid_phase).sum() / valid_phase.sum().clamp_min(1.0)
    total = 0.5 * det_loss + phase_loss
    return total, det_loss.detach(), phase_loss.detach()


def make_balanced_train_loader(ds, df: pd.DataFrame, batch_size: int = 32, seed: int = 42, num_workers: int = 0) -> DataLoader:
    is_eq = df["trace_category"].astype(str).str.lower().str.contains("earthquake")
    counts = is_eq.value_counts().to_dict()
    weights = [1.0 / counts[bool(v)] for v in is_eq]
    sampler = WeightedRandomSampler(
        weights, num_samples=len(ds), replacement=True,
        generator=torch.Generator().manual_seed(seed)
    )
    return DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=torch.cuda.is_available())


def pretrain_ssl_masked_reconstruction(
    ssl_model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int = 10,
    lr: float = 1.5e-3,
    mask_ratio: float = 0.35,
    block_samples: int = 100,
) -> pd.DataFrame:
    """Self-supervised masked waveform reconstruction using ONLY STEAD training waveforms (labels ignored)."""
    ssl_model = ssl_model.to(device)
    opt = torch.optim.AdamW(ssl_model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = []
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        ssl_model.train()
        running_mse = 0.0
        n_batches = 0
        for batch in train_loader:
            x = batch[0].to(device, non_blocking=True)  # (B, 3, L); labels in batch[1:] are ignored!
            B_sz, C, L = x.shape
            n_blocks = (L + block_samples - 1) // block_samples
            mask = (torch.rand(B_sz, 1, n_blocks, device=device) < mask_ratio)
            mask = mask.repeat_interleave(block_samples, dim=-1)[..., :L].float()
            mask[:, :, n_blocks // 2] = 1.0  # ensure >=1 masked position

            corrupted = x * (1.0 - mask)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = ssl_model(corrupted)
                mse = (((pred - x) ** 2) * mask).sum() / (mask.sum() * C).clamp_min(1.0)
                # First-difference envelope consistency on masked intervals
                dx_true = x[:, :, 1:] - x[:, :, :-1]
                dx_pred = pred[:, :, 1:] - pred[:, :, :-1]
                dmask = mask[:, :, 1:]
                diff_loss = (((dx_pred - dx_true) ** 2) * dmask).sum() / (dmask.sum() * C).clamp_min(1.0)
                loss = mse + 0.5 * diff_loss

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(ssl_model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            running_mse += float(mse.item())
            n_batches += 1
        sched.step()
        elapsed = time.perf_counter() - t0
        avg_mse = running_mse / max(1, n_batches)
        history.append({"epoch": ep, "masked_mse": avg_mse, "seconds": round(elapsed, 2)})
        print(f"  [SSL] Epoch {ep:02d}/{epochs:02d} | Masked MSE: {avg_mse:.5f} | {elapsed:.1f}s")
    return pd.DataFrame(history)


def train_picker(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 12,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    patience: int = 4,
    tag: str = "model",
) -> Tuple[nn.Module, pd.DataFrame]:
    """Train supervised or LoRA-adapted picker with validation early stopping & AMP."""
    model = model.to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    wait = 0
    history = []

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_tot = tr_det = tr_ph = 0.0
        n_tr = 0
        for batch in train_loader:
            x, y_ev, y_ph, valid_ph, *_ = batch
            x = x.to(device, non_blocking=True)
            y_ev = y_ev.to(device, non_blocking=True)
            y_ph = y_ph.to(device, non_blocking=True)
            valid_ph = valid_ph.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                ev_log, ph_log = model(x)
                loss, ld, lp = multitask_seismic_loss(ev_log, ph_log, y_ev, y_ph, valid_ph)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(trainable_params, 1.0)
            scaler.step(opt)
            scaler.update()

            tr_tot += float(loss.item())
            tr_det += float(ld.item())
            tr_ph += float(lp.item())
            n_tr += 1

        sched.step()

        model.eval()
        va_tot = va_det = va_ph = 0.0
        n_va = 0
        with torch.no_grad():
            for batch in val_loader:
                x, y_ev, y_ph, valid_ph, *_ = batch
                x = x.to(device, non_blocking=True)
                y_ev = y_ev.to(device, non_blocking=True)
                y_ph = y_ph.to(device, non_blocking=True)
                valid_ph = valid_ph.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    ev_log, ph_log = model(x)
                    loss, ld, lp = multitask_seismic_loss(ev_log, ph_log, y_ev, y_ph, valid_ph)
                va_tot += float(loss.item())
                va_det += float(ld.item())
                va_ph += float(lp.item())
                n_va += 1

        tr_l = tr_tot / max(1, n_tr)
        va_l = va_tot / max(1, n_va)
        elapsed = time.perf_counter() - t0
        history.append({
            "epoch": ep,
            "train_loss": tr_l,
            "train_det_loss": tr_det / max(1, n_tr),
            "train_phase_loss": tr_ph / max(1, n_tr),
            "val_loss": va_l,
            "val_det_loss": va_det / max(1, n_va),
            "val_phase_loss": va_ph / max(1, n_va),
            "seconds": round(elapsed, 2),
        })
        improved = ""
        if va_l < best_val - 1e-4:
            best_val = va_l
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
            improved = " *"
        else:
            wait += 1
        print(f"  [{tag}] Ep {ep:02d}/{epochs:02d} | train={tr_l:.4f} val={va_l:.4f} ({elapsed:.1f}s){improved}")
        if wait >= patience:
            print(f"  [{tag}] Early stopping triggered at epoch {ep}.")
            break

    model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


def pick_strongest_peak(prob_curve: np.ndarray, fs: float = 100.0, threshold: float = 0.30, edge_guard_samples: int = 50) -> Tuple[float, float]:
    """Select strongest local peak above `threshold` using scipy `find_peaks` with a 0.5 s edge margin
    selected on validation to avoid padding boundary artifacts without consulting test annotations.
    """
    L = len(prob_curve)
    lo = edge_guard_samples if L > 2 * edge_guard_samples else 0
    hi = L - edge_guard_samples if L > 2 * edge_guard_samples else L
    sub = prob_curve[lo:hi]
    peaks, _ = find_peaks(sub, height=threshold, distance=int(0.5 * fs))
    if len(peaks) > 0:
        best_rel = int(peaks[np.argmax(sub[peaks])])
        idx = lo + best_rel
        return idx / fs, float(prob_curve[idx])
    idx = lo + int(np.argmax(sub))
    conf = float(prob_curve[idx])
    return (idx / fs if conf >= threshold else float("nan")), conf


@torch.no_grad()
def predict_60s_loader(model: nn.Module, loader: DataLoader, device: torch.device, fs: float = 100.0, pick_threshold: float = 0.30) -> pd.DataFrame:
    model.eval()
    rows = []
    for batch in loader:
        x, y_ev, _, _, names, p_true, s_true = batch
        ev_logits, ph_logits = model(x.to(device, non_blocking=True))
        ev_scores = torch.sigmoid(ev_logits).cpu().numpy()
        ph_probs = torch.softmax(ph_logits, dim=1).cpu().numpy()
        for i, name in enumerate(names):
            p_pred, p_prob = pick_strongest_peak(ph_probs[i, 1], fs=fs, threshold=pick_threshold)
            s_pred, s_prob = pick_strongest_peak(ph_probs[i, 2], fs=fs, threshold=pick_threshold)
            rows.append({
                "trace_name": str(name),
                "is_event": int(y_ev[i].item()),
                "event_score": float(ev_scores[i]),
                "p_truth": float(p_true[i].item()),
                "s_truth": float(s_true[i].item()),
                "p_pred": p_pred,
                "p_prob": p_prob,
                "s_pred": s_pred,
                "s_prob": s_prob,
            })
    return pd.DataFrame(rows)


@torch.no_grad()
def predict_120s_overlapping_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    fs: float = 100.0,
    window_samples: int = 6000,
    stride_samples: int = 3000,
    pick_threshold: float = 0.30,
) -> pd.DataFrame:
    """Evaluate 120-second INSTANCE waveforms in overlapping 60-second windows (0-60s, 30-90s, 60-120s)
    without using ground-truth pick times to choose the input crop!
    """
    model.eval()
    rows = []
    # Raised-cosine / triangular blending weights for smooth overlap-add
    blend = np.hanning(window_samples).astype(np.float32) + 0.05
    blend_t = torch.from_numpy(blend).to(device).view(1, 1, window_samples)

    for batch in loader:
        x_full, y_ev, _, _, names, p_true, s_true = batch
        x_full = x_full.to(device, non_blocking=True)  # (B, 3, 12000)
        B_sz, _, L_total = x_full.shape
        acc_probs = torch.zeros(B_sz, 3, L_total, device=device)
        acc_weights = torch.zeros(1, 1, L_total, device=device)
        win_ev_scores = []

        starts = list(range(0, max(1, L_total - window_samples + 1), stride_samples))
        if starts[-1] + window_samples < L_total:
            starts.append(L_total - window_samples)

        for st in starts:
            x_win = x_full[:, :, st : st + window_samples]
            # Per-window demeaning & peak normalization matching 60s training distribution
            x_win = x_win - x_win.mean(dim=-1, keepdim=True)
            x_win = x_win / (x_win.abs().amax(dim=(1, 2), keepdim=True) + 1e-6)
            ev_logits, ph_logits = model(x_win)
            win_ev_scores.append(torch.sigmoid(ev_logits))
            ph_prob = torch.softmax(ph_logits, dim=1)
            acc_probs[:, :, st : st + window_samples] += ph_prob * blend_t
            acc_weights[:, :, st : st + window_samples] += blend_t

        merged_probs = (acc_probs / acc_weights.clamp_min(1e-6)).cpu().numpy()
        ev_scores = torch.stack(win_ev_scores, dim=1).amax(dim=1).cpu().numpy()

        for i, name in enumerate(names):
            p_pred, p_prob = pick_strongest_peak(merged_probs[i, 1], fs=fs, threshold=pick_threshold)
            s_pred, s_prob = pick_strongest_peak(merged_probs[i, 2], fs=fs, threshold=pick_threshold)
            rows.append({
                "trace_name": str(name),
                "is_event": int(y_ev[i].item()),
                "event_score": float(ev_scores[i]),
                "p_truth": float(p_true[i].item()),
                "s_truth": float(s_true[i].item()),
                "p_pred": p_pred,
                "p_prob": p_prob,
                "s_pred": s_pred,
                "s_prob": s_prob,
            })
    return pd.DataFrame(rows)


def select_validation_threshold(val_preds: pd.DataFrame) -> float:
    thresholds = np.linspace(0.10, 0.90, 81)
    y_true = val_preds["is_event"].to_numpy().astype(int)
    scores = val_preds["event_score"].to_numpy()
    f1s = [f1_score(y_true, (scores >= t).astype(int), zero_division=0) for t in thresholds]
    return float(thresholds[int(np.argmax(f1s))])


def compute_comprehensive_metrics(
    preds: pd.DataFrame,
    event_threshold: float,
    tolerance_s: float = 0.50,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute detection (Acc, Prec, Rec, F1, PR-AUC, ROC-AUC, CM), phase picking
    (Pick Precision, Pick Recall, Pick F1 at <=0.5 s, MAE, MedAE), and 95% bootstrap CIs.
    """
    y_true = preds["is_event"].to_numpy().astype(int)
    scores = preds["event_score"].to_numpy()
    y_hat = (scores >= event_threshold).astype(int)

    acc = float(accuracy_score(y_true, y_hat))
    prec_c, rec_c, f1_c, _ = precision_recall_fscore_support(y_true, y_hat, labels=[0, 1], zero_division=0)
    pr_auc = float(average_precision_score(y_true, scores)) if len(np.unique(y_true)) > 1 else float("nan")
    roc_auc = float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) > 1 else float("nan")
    cm = confusion_matrix(y_true, y_hat, labels=[0, 1]).tolist()

    out: Dict[str, Any] = {
        "n_traces": int(len(preds)),
        "event_threshold": float(event_threshold),
        "det_accuracy": acc,
        "det_eq_precision": float(prec_c[1]),
        "det_eq_recall": float(rec_c[1]),
        "det_eq_f1": float(f1_c[1]),
        "det_noise_precision": float(prec_c[0]),
        "det_noise_recall": float(rec_c[0]),
        "det_noise_f1": float(f1_c[0]),
        "det_macro_f1": float(np.mean(f1_c)),
        "det_pr_auc": pr_auc,
        "det_roc_auc": roc_auc,
        "confusion_matrix": cm,
    }

    for ph in ("p", "s"):
        has_truth = (preds["is_event"] == 1) & preds[f"{ph}_truth"].notna()
        is_noise = preds["is_event"] == 0
        # Evaluate phase picking over traces with confirmed status (annotated events + confirmed noise)
        eval_sub = preds[has_truth | is_noise].copy()
        ann_sub = preds[has_truth].copy()
        n_ann = int(len(ann_sub))

        err = (ann_sub[f"{ph}_pred"] - ann_sub[f"{ph}_truth"]).abs()
        tp = int((err <= tolerance_s).sum())
        wrong_time_fp = int((err > tolerance_s).sum())
        noise_fp = int(preds.loc[is_noise, f"{ph}_pred"].notna().sum())
        fp = wrong_time_fp + noise_fp
        fn = n_ann - tp

        p_prec = tp / max(1, tp + fp)
        p_rec = tp / max(1, n_ann)
        p_f1 = 2 * p_prec * p_rec / max(1e-8, p_prec + p_rec)
        picked_err = err.dropna()

        out[f"{ph}_annotated"] = n_ann
        out[f"{ph}_picked_on_eq"] = int(picked_err.shape[0])
        out[f"{ph}_tp_0p5s"] = tp
        out[f"{ph}_fp_total"] = fp
        out[f"{ph}_precision"] = float(p_prec)
        out[f"{ph}_recall_0p5s"] = float(p_rec)
        out[f"{ph}_f1"] = float(p_f1)
        out[f"{ph}_mae_s"] = float(picked_err.mean()) if len(picked_err) else float("nan")
        out[f"{ph}_medae_s"] = float(picked_err.median()) if len(picked_err) else float("nan")

    # Bootstrap 95% CIs for key headline metrics
    if n_bootstrap > 0 and len(preds) >= 20:
        rng = np.random.default_rng(seed)
        b_det_f1, b_p_f1, b_s_f1 = [], [], []
        n = len(preds)
        for _ in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            sub = preds.iloc[idx]
            yt = sub["is_event"].to_numpy().astype(int)
            yh = (sub["event_score"].to_numpy() >= event_threshold).astype(int)
            b_det_f1.append(f1_score(yt, yh, zero_division=0))
            for ph, store in (("p", b_p_f1), ("s", b_s_f1)):
                ht = (sub["is_event"] == 1) & sub[f"{ph}_truth"].notna()
                nz = sub["is_event"] == 0
                asub = sub[ht]
                e = (asub[f"{ph}_pred"] - asub[f"{ph}_truth"]).abs()
                tp_b = int((e <= tolerance_s).sum())
                fp_b = int((e > tolerance_s).sum()) + int(sub.loc[nz, f"{ph}_pred"].notna().sum())
                pr = tp_b / max(1, tp_b + fp_b)
                rc = tp_b / max(1, len(asub))
                store.append(2 * pr * rc / max(1e-8, pr + rc))
        out["det_eq_f1_ci95"] = [round(float(np.percentile(b_det_f1, 2.5)), 4), round(float(np.percentile(b_det_f1, 97.5)), 4)]
        out["p_f1_ci95"] = [round(float(np.percentile(b_p_f1, 2.5)), 4), round(float(np.percentile(b_p_f1, 97.5)), 4)]
        out["s_f1_ci95"] = [round(float(np.percentile(b_s_f1, 2.5)), 4), round(float(np.percentile(b_s_f1, 97.5)), 4)]

    return out


def profile_inference_cost(model: nn.Module, device: torch.device, n_samples: int = 6000) -> Dict[str, Any]:
    """Measure parameter counts, checkpoint footprint, peak GPU memory, and GPU/CPU latency."""
    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)

    model = model.to(device).eval()
    x1 = torch.randn(1, 3, n_samples, device=device)
    x16 = torch.randn(16, 3, n_samples, device=device)

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for _ in range(5):
            model(x1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_iter = 30
        for _ in range(n_iter):
            model(x1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat_single_ms = 1000.0 * (time.perf_counter() - t0) / n_iter

        for _ in range(3):
            model(x16)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        for _ in range(10):
            model(x16)
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat_batch_per_trace_ms = 1000.0 * (time.perf_counter() - t1) / (10 * 16)

    peak_gpu_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    # CPU single-trace latency
    cpu_model = copy.deepcopy(model).cpu().eval()
    x_cpu = torch.randn(1, 3, n_samples)
    with torch.no_grad():
        cpu_model(x_cpu)
        t2 = time.perf_counter()
        for _ in range(8):
            cpu_model(x_cpu)
        cpu_single_ms = 1000.0 * (time.perf_counter() - t2) / 8
    del cpu_model

    return {
        "total_params": int(total_p),
        "trainable_params": int(train_p),
        "param_size_mb": round(float(size_mb), 3),
        "gpu_single_ms": round(float(lat_single_ms), 3),
        "gpu_batch16_per_trace_ms": round(float(lat_batch_per_trace_ms), 3),
        "cpu_single_ms": round(float(cpu_single_ms), 3),
        "peak_gpu_mem_mb": round(float(peak_gpu_mb), 2),
    }
