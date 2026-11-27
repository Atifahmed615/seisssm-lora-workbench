"""Interactive Streamlit Web Application for Self-Supervised Seismic Event Detection
and Phase Picking Across STEAD and INSTANCE (SeisSSM + SSL + Rank-8 LoRA).

Author: Muhammad Atif Ahmed (CS116/2026)
Department of Computer & Information Systems Engineering, NED University
"""
from __future__ import annotations

import hashlib
import io
import json
from math import gcd
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import resample_poly
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
import streamlit as st
import torch

from src.data_utils import normalize_waveform
from src.models import (
    PhaseNetBaseline,
    SeisBackbonePicker,
    apply_lora_to_ssm,
    count_parameters,
)
from src.train_eval import compute_comprehensive_metrics, pick_strongest_peak

# ---------------------------------------------------------------------------
# Paths & Page Setup
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
CKPT_DIR = ROOT_DIR / "checkpoints"
if not CKPT_DIR.exists() and (ROOT_DIR / "results" / "checkpoints").exists():
    CKPT_DIR = ROOT_DIR / "results" / "checkpoints"

RESULTS_DIR = ROOT_DIR / "results"
TAB_DIR = RESULTS_DIR / "tables"
FIG_DIR = RESULTS_DIR / "figures"
SAMPLES_PATH = ROOT_DIR / "demo_samples" / "heldout_test_waveforms.npz"

st.set_page_config(
    page_title="SeisSSM & LoRA Seismic Workbench",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Theme-neutral CSS: readable in both Streamlit Dark Mode and Light Mode
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.10);
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 10px;
        padding: 12px 14px;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.55rem !important;
    }
    div[data-testid="stMetricDelta"] > div {
        white-space: normal !important;
        font-size: 0.84rem !important;
    }
    .badge-ok {
        display: inline-block; padding: 3px 10px; border-radius: 999px;
        background: rgba(34, 197, 94, 0.16);
        border: 1px solid rgba(34, 197, 94, 0.45);
        color: #22c55e; font-weight: 600; font-size: 0.80rem;
    }
    .badge-warn {
        display: inline-block; padding: 3px 10px; border-radius: 999px;
        background: rgba(245, 158, 11, 0.16);
        border: 1px solid rgba(245, 158, 11, 0.45);
        color: #f59e0b; font-weight: 600; font-size: 0.80rem;
    }
    .badge-err {
        display: inline-block; padding: 3px 10px; border-radius: 999px;
        background: rgba(239, 68, 68, 0.16);
        border: 1px solid rgba(239, 68, 68, 0.45);
        color: #f87171; font-weight: 600; font-size: 0.80rem;
    }
    .badge-noise {
        display: inline-block; padding: 3px 10px; border-radius: 999px;
        background: rgba(56, 189, 248, 0.16);
        border: 1px solid rgba(56, 189, 248, 0.45);
        color: #38bdf8; font-weight: 600; font-size: 0.80rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Model Registry & Safe Cached Checkpoint Loader (weights_only=True + Warm-Up)
# ---------------------------------------------------------------------------
MODEL_REGISTRY: Dict[str, Dict[str, str]] = {
    "SeisSSM + SSL (100% STEAD) — Proposed Primary": {
        "file": "ssm_ssl_100_best.pt",
        "arch": "ssm",
        "train_domain": "STEAD",
        "desc": "Pretrained via 35% 1.0s masked waveform reconstruction on STEAD train, fine-tuned on 100% STEAD.",
    },
    "SeisSSM + Rank-8 LoRA (10% INSTANCE) — Adapted": {
        "file": "instance_lora_10pct_best.pt",
        "arch": "ssm_lora",
        "train_domain": "INSTANCE",
        "desc": "Frozen SeisSSM+SSL adapted on 244 disjoint Italian INSTANCE traces (32 quakes) using Rank-8 LoRA (12.21% params).",
    },
    "SeisSSM Scratch (100% STEAD)": {
        "file": "ssm_scratch_100_best.pt",
        "arch": "ssm",
        "train_domain": "STEAD",
        "desc": "Compact bidirectional selective state-space model (376.9K params) trained from scratch on 100% STEAD.",
    },
    "SeisSSM + SSL (25% STEAD Budget)": {
        "file": "ssm_ssl_25_best.pt",
        "arch": "ssm",
        "train_domain": "STEAD",
        "desc": "Low-label STEAD fine-tuning (1,751 traces) initialized from STEAD-only masked SSL.",
    },
    "SeisSSM + SSL (10% STEAD Budget)": {
        "file": "ssm_ssl_10_best.pt",
        "arch": "ssm",
        "train_domain": "STEAD",
        "desc": "Scarce-label STEAD fine-tuning (699 traces) initialized from STEAD-only masked SSL.",
    },
    "SeisCNN Scratch (100% STEAD Baseline)": {
        "file": "cnn_scratch_100_best.pt",
        "arch": "cnn",
        "train_domain": "STEAD",
        "desc": "Shared-stem dilated 1D residual CNN baseline (253.6K params) sharing identical stem, skip U-decoder, and heads.",
    },
    "SeisCNN + SSL (100% STEAD Baseline)": {
        "file": "cnn_ssl_100_best.pt",
        "arch": "cnn",
        "train_domain": "STEAD",
        "desc": "Shared-stem dilated CNN (253.6K params) initialized from masked waveform reconstruction.",
    },
    "PhaseNet-Scratch (100% STEAD U-Net Baseline)": {
        "file": "phasenet_scratch_100_best.pt",
        "arch": "phasenet",
        "train_domain": "STEAD",
        "desc": "Supervised 4-stage 1D U-Net baseline (451.6K params) augmented with a bottleneck event detection head.",
    },
}


def _instantiate_arch(arch: str) -> torch.nn.Module:
    if arch == "ssm":
        return SeisBackbonePicker("ssm")
    if arch == "ssm_lora":
        return apply_lora_to_ssm(SeisBackbonePicker("ssm"), rank=8, alpha=16.0)
    if arch == "cnn":
        return SeisBackbonePicker("cnn")
    if arch == "phasenet":
        return PhaseNetBaseline()
    raise ValueError(f"Unknown architecture key: {arch}")


def describe_regime(model_label: str, trace_dataset: str, cal_thresh: float) -> str:
    m_dom = MODEL_REGISTRY[model_label]["train_domain"]
    if trace_dataset == "STEAD":
        tag = "In-Domain" if m_dom == "STEAD" else "Cross-Domain (INST→STEAD)"
    elif trace_dataset == "INSTANCE":
        tag = "Adapted (INST)" if m_dom == "INSTANCE" else "Zero-Shot (STEAD→INST)"
    else:
        tag = f"OOD ({m_dom} cal.)"
    return f"{tag} · τ={cal_thresh:.2f}"


@st.cache_resource(show_spinner=False)
def load_trained_model(model_label: str) -> Tuple[torch.nn.Module, float, dict, dict]:
    spec = MODEL_REGISTRY[model_label]
    ckpt_path = CKPT_DIR / spec["file"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Safe checkpoint loading: weights_only=True prevents arbitrary pickle execution
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = _instantiate_arch(spec["arch"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    with torch.no_grad():
        _ = model(torch.zeros(1, 3, 6000, device=device))
    if device.type == "cuda":
        torch.cuda.synchronize()

    tot_p, trn_p = count_parameters(model)
    p_counts = {
        "total": int(tot_p),
        "trainable": int(trn_p),
        "trainable_pct": round(100.0 * trn_p / max(1, tot_p), 2),
    }
    return (
        model,
        float(ckpt.get("event_threshold", 0.5)),
        ckpt.get("metrics", {}),
        p_counts,
    )


@st.cache_data(show_spinner=False)
def load_bundled_samples() -> Tuple[List[dict], Dict[str, np.ndarray]]:
    if not SAMPLES_PATH.exists():
        return [], {}
    npz = np.load(SAMPLES_PATH, allow_pickle=False)
    meta_json = json.loads(str(npz["metadata_json"]))
    waveforms = {item["id"]: np.asarray(npz[item["id"]], dtype=np.float32) for item in meta_json}
    return meta_json, waveforms


# ---------------------------------------------------------------------------
# Strict Upload Validation & Sampling-Rate Resampling
# ---------------------------------------------------------------------------
TIME_LIKE_COLS = {"time", "time_s", "timestamp", "t", "sec", "seconds", "sample", "index", "idx", "unnamed: 0"}


def parse_and_validate_upload(file_bytes: bytes, filename: str, input_fs: float) -> Tuple[np.ndarray, List[str]]:
    """Parse .npy, .npz, or .csv waveform upload, strip time/index columns, resample to 100 Hz
    if needed, and run strict shape, NaN/Inf, duration, and dead-channel validation checks.
    """
    notes: List[str] = []
    fname = filename.lower().strip()
    bio = io.BytesIO(file_bytes)

    if fname.endswith(".npy"):
        arr = np.load(bio, allow_pickle=False)
    elif fname.endswith(".npz"):
        with np.load(bio, allow_pickle=False) as zf:
            cand_keys = [
                k for k in zf.files
                if zf[k].ndim == 2 and (3 in zf[k].shape) and np.issubdtype(zf[k].dtype, np.number)
            ]
            if not cand_keys:
                shapes_info = {k: zf[k].shape for k in zf.files}
                raise ValueError(
                    f"No 2D 3-channel numeric array `(3, L)` or `(L, 3)` found in `{filename}` "
                    f"(detected arrays: {shapes_info})."
                )
            chosen_key = next((k for k in ("waveform", "data", "x", "trace") if k in cand_keys), cand_keys[0])
            arr = zf[chosen_key]
            notes.append(f"Loaded array `{chosen_key}` from `.npz`.")
    elif fname.endswith(".csv"):
        df = pd.read_csv(bio)
        if df.empty:
            raise ValueError(f"Uploaded CSV `{filename}` is empty.")
        num_df = df.select_dtypes(include=[np.number]).copy()
        # Drop explicit time/index column names
        drop_cols = [c for c in num_df.columns if c.strip().lower() in TIME_LIKE_COLS]
        if drop_cols:
            num_df = num_df.drop(columns=drop_cols)
            notes.append(f"Dropped time/index column(s): {drop_cols}.")
        # If 4 numeric columns remain and column 0 is strictly monotonic (unlabeled time/sample index), drop it
        if num_df.shape[1] == 4:
            col0 = num_df.iloc[:, 0].to_numpy()
            diffs = np.diff(col0)
            if len(diffs) > 10 and (np.all(diffs > 0) or np.all(diffs >= 0)):
                dropped_name = num_df.columns[0]
                num_df = num_df.iloc[:, 1:]
                notes.append(f"Dropped monotonic index/time column `{dropped_name}`.")
        # Match explicit Z, N, E channel suffixes if available
        if num_df.shape[1] >= 3:
            z_c = [c for c in num_df.columns if c.strip().upper().endswith("Z")]
            n_c = [c for c in num_df.columns if c.strip().upper().endswith(("N", "1"))]
            e_c = [c for c in num_df.columns if c.strip().upper().endswith(("E", "2"))]
            if len(z_c) == 1 and len(n_c) == 1 and len(e_c) == 1:
                num_df = num_df[[z_c[0], n_c[0], e_c[0]]]
                notes.append(f"Ordered CSV channels as (Z, N, E) = {[z_c[0], n_c[0], e_c[0]]}.")
        if num_df.shape[1] != 3:
            raise ValueError(
                f"Expected exactly 3 seismic component columns `(Z, N, E)` in `{filename}`, "
                f"but found {num_df.shape[1]} numeric data columns: {list(num_df.columns)}."
            )
        arr = num_df.to_numpy()
    else:
        raise ValueError(f"Unsupported file extension in `{filename}`. Upload `.npy`, `.npz`, or `.csv`.")

    if arr.ndim != 2:
        raise ValueError(f"Waveform must be a 2D array `(3, L)` or `(L, 3)`, got shape `{arr.shape}`.")
    if arr.shape[0] != 3 and arr.shape[1] == 3:
        arr = arr.T
    if arr.shape[0] != 3:
        raise ValueError(f"Expected 3 channels `(Z, N, E)`, got shape `{arr.shape}`.")

    arr = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(arr).all():
        n_bad = int((~np.isfinite(arr)).sum())
        raise ValueError(f"Waveform contains {n_bad} NaN or Inf values. Clean missing samples before inference.")

    # Resample to 100 Hz if input_fs differs
    if abs(input_fs - 100.0) > 1e-2:
        up = int(round(100.0 * 10))
        down = int(round(input_fs * 10))
        g = gcd(up, down)
        up //= g
        down //= g
        arr = resample_poly(arr, up=up, down=down, axis=1).astype(np.float32)
        notes.append(f"Resampled waveform from `{input_fs:g} Hz` to `100 Hz` (`{arr.shape[1]}` samples).")

    dur_s = arr.shape[1] / 100.0
    if dur_s < 5.0:
        raise ValueError(f"Waveform is too short (`{dur_s:.2f} s`, `{arr.shape[1]}` samples at 100 Hz; minimum `5.0 s`).")
    if dur_s > 600.0:
        raise ValueError(f"Waveform exceeds maximum interactive duration (`{dur_s:.1f} s` > `600 s`). Trim window first.")

    ch_std = np.std(arr, axis=1)
    if np.all(ch_std < 1e-8):
        raise ValueError("All three channels are flat/zero (`std < 1e-8`). Check sensor gain or units.")
    if np.any(ch_std < 1e-8):
        dead = [c for c, s in zip(("Z", "N", "E"), ch_std) if s < 1e-8]
        notes.append(f"Warning: Dead/flat channel(s) detected on {dead}; single/two-component accuracy may degrade.")

    if abs(dur_s - 60.0) > 0.5 and abs(dur_s - 120.0) > 0.5:
        notes.append(f"Non-standard window duration (`{dur_s:.1f} s`); scanning via 60 s normalized window(s).")

    return arr, notes


# ---------------------------------------------------------------------------
# Cached Forward Pass (Decoupled from Threshold Sliders!) & Fast Post-Processing
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=64)
def cached_forward_pass(
    model_label: str,
    trace_key: str,
    _raw_waveform: np.ndarray,
    fs: float = 100.0,
) -> dict:
    """Execute PyTorch forward pass ONCE per (model_label, trace_key) and cache posterior
    probabilities so threshold/zoom slider adjustments run instantaneously without model re-runs.
    """
    model, _, _, _ = load_trained_model(model_label)
    device = next(model.parameters()).device
    wav = np.asarray(_raw_waveform, dtype=np.float32)
    L_total = wav.shape[1]
    win_len = 6000
    stride = 3000

    with torch.no_grad():
        if L_total <= win_len:
            wav_pad = np.pad(wav, ((0, 0), (0, win_len - L_total)), mode="edge") if L_total < win_len else wav
            norm_wav = normalize_waveform(wav_pad)
            x_t = torch.from_numpy(norm_wav).unsqueeze(0).to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            ev_logit, ph_logits = model(x_t)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - t0) * 1000.0

            ev_score = float(torch.sigmoid(ev_logit).item())
            probs = torch.softmax(ph_logits, dim=1)[0, :, :L_total].cpu().numpy()
            display_wav = norm_wav[:, :L_total]
        else:
            display_wav = normalize_waveform(wav)
            blend = np.hanning(win_len).astype(np.float32) + 0.05
            acc_probs = np.zeros((3, L_total), dtype=np.float32)
            acc_w = np.zeros((1, L_total), dtype=np.float32)
            starts = list(range(0, L_total - win_len + 1, stride))
            if starts[-1] + win_len < L_total:
                starts.append(L_total - win_len)

            win_tensors = [
                torch.from_numpy(normalize_waveform(wav[:, st_i : st_i + win_len])).unsqueeze(0).to(device)
                for st_i in starts
            ]
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            win_outs = [model(xt) for xt in win_tensors]
            if device.type == "cuda":
                torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - t0) * 1000.0

            win_scores = []
            for st_i, (ev_l, ph_l) in zip(starts, win_outs):
                win_scores.append(float(torch.sigmoid(ev_l).item()))
                pr = torch.softmax(ph_l, dim=1)[0].cpu().numpy()
                acc_probs[:, st_i : st_i + win_len] += pr * blend[None, :]
                acc_w[:, st_i : st_i + win_len] += blend[None, :]

            probs = acc_probs / np.maximum(acc_w, 1e-6)
            ev_score = float(max(win_scores))

    return {
        "display_wav": display_wav,
        "probs": probs,
        "event_score": ev_score,
        "latency_ms": latency_ms,
        "duration_s": L_total / fs,
    }


def extract_picks_from_cached(fwd: dict, pick_threshold: float, fs: float = 100.0) -> dict:
    p_pred, p_conf = pick_strongest_peak(fwd["probs"][1], fs=fs, threshold=pick_threshold)
    s_pred, s_conf = pick_strongest_peak(fwd["probs"][2], fs=fs, threshold=pick_threshold)
    return {
        **fwd,
        "p_pred_s": p_pred,
        "p_conf": p_conf,
        "s_pred_s": s_pred,
        "s_conf": s_conf,
    }


@torch.no_grad()
def extract_introspection_features(model: torch.nn.Module, raw_waveform: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
    if not (hasattr(model, "encoder") and hasattr(model, "attn_pool")):
        return None, None, 60.0
    device = next(model.parameters()).device
    wav = np.asarray(raw_waveform, dtype=np.float32)
    L_total = wav.shape[1]
    win_len = 6000
    if L_total <= win_len:
        sub = np.pad(wav, ((0, 0), (0, win_len - L_total)), mode="edge") if L_total < win_len else wav
        x_t = torch.from_numpy(normalize_waveform(sub)).unsqueeze(0).to(device)
        z, _ = model.encoder(x_t)
        w = torch.softmax(model.attn_pool(z.transpose(1, 2)), dim=1)[0, :, 0]
        return w.cpu().numpy(), z[0].cpu().numpy(), min(60.0, L_total / 100.0)

    best_sc = -1.0
    best_w, best_z = None, None
    for st_i in range(0, L_total - win_len + 1, 3000):
        x_t = torch.from_numpy(normalize_waveform(wav[:, st_i : st_i + win_len])).unsqueeze(0).to(device)
        ev_l, _ = model(x_t)
        sc = float(torch.sigmoid(ev_l).item())
        if sc > best_sc:
            best_sc = sc
            z, _ = model.encoder(x_t)
            w = torch.softmax(model.attn_pool(z.transpose(1, 2)), dim=1)[0, :, 0]
            best_w, best_z = w.cpu().numpy(), z[0].cpu().numpy()
    return best_w, best_z, 60.0


def tolerance_badge_html(abs_err: float, conf: float) -> str:
    ms = abs_err * 1000.0
    if abs_err <= 0.10:
        return f'<span class="badge-ok">✓ ≤0.1s & ≤0.5s ({ms:.0f} ms) · Conf {conf:.2f}</span>'
    if abs_err <= 0.50:
        return f'<span class="badge-warn">✓ ≤0.5s | ✗ >0.1s ({ms:.0f} ms) · Conf {conf:.2f}</span>'
    return f'<span class="badge-err">✗ Missed ±0.5s ({abs_err:.2f} s err) · Conf {conf:.2f}</span>'


def compute_zoom_range(res: dict, meta: dict, zoom_pad_s: float) -> Optional[List[float]]:
    if zoom_pad_s <= 0:
        return None
    pts = [float(v) for v in (meta.get("p_arrival_s"), meta.get("s_arrival_s"), res["p_pred_s"], res["s_pred_s"]) if v is not None and np.isfinite(v)]
    if not pts:
        return None
    lo = max(0.0, min(pts) - zoom_pad_s)
    hi = min(res["duration_s"], max(pts) + zoom_pad_s)
    if hi - lo < 4.0:
        mid = 0.5 * (lo + hi)
        lo = max(0.0, mid - 2.0)
        hi = min(res["duration_s"], mid + 2.0)
    return [lo, hi]


def make_seismogram_figure(
    res: dict,
    meta: dict,
    model_name: str,
    pick_threshold: float,
    x_range: Optional[List[float]] = None,
    fs: float = 100.0,
) -> go.Figure:
    wav = res["display_wav"]
    probs = res["probs"]
    L = wav.shape[1]
    t = np.arange(L) / fs

    p_true = meta.get("p_arrival_s")
    s_true = meta.get("s_arrival_s")
    p_pred = res["p_pred_s"]
    s_pred = res["s_pred_s"]

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.045,
        row_heights=[0.21, 0.21, 0.21, 0.37],
        subplot_titles=(
            "Vertical Component (Z — Normalized Ground Motion)",
            "North–South Component (N — Normalized Ground Motion)",
            "East–West Component (E — Normalized Ground Motion)",
            f"Posterior Phase Arrival Probabilities — {model_name}",
        ),
    )

    ch_colors = ["#60a5fa", "#93c5fd", "#7dd3fc"]
    ch_names = ["Z", "N", "E"]
    for idx in range(3):
        fig.add_trace(
            go.Scattergl(
                x=t,
                y=wav[idx],
                mode="lines",
                line=dict(color=ch_colors[idx], width=1.25),
                name=f"Channel {ch_names[idx]}",
                showlegend=False,
            ),
            row=idx + 1,
            col=1,
        )
        fig.update_yaxes(title_text=ch_names[idx], range=[-1.08, 1.08], row=idx + 1, col=1)

    fig.add_trace(
        go.Scatter(
            x=t, y=probs[1], mode="lines",
            line=dict(color="#ef4444", width=2.3),
            fill="tozeroy", fillcolor="rgba(239, 68, 68, 0.16)",
            name="Pred P Prob",
        ),
        row=4, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=t, y=probs[2], mode="lines",
            line=dict(color="#3b82f6", width=2.3),
            fill="tozeroy", fillcolor="rgba(59, 130, 246, 0.16)",
            name="Pred S Prob",
        ),
        row=4, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=t, y=probs[0], mode="lines",
            line=dict(color="#94a3b8", width=1.0, dash="dot"),
            name="Noise Prob",
        ),
        row=4, col=1,
    )

    if p_true is not None and np.isfinite(p_true):
        fig.add_trace(
            go.Scatter(x=[None], y=[None], mode="lines", line=dict(color="#f59e0b", width=2.4, dash="dot"), name=f"True P ({p_true:.2f}s)"),
            row=4, col=1,
        )
    if s_true is not None and np.isfinite(s_true):
        fig.add_trace(
            go.Scatter(x=[None], y=[None], mode="lines", line=dict(color="#22c55e", width=2.4, dash="dot"), name=f"True S ({s_true:.2f}s)"),
            row=4, col=1,
        )

    fig.add_hline(
        y=pick_threshold,
        line_dash="dot",
        line_color="rgba(148, 163, 184, 0.65)",
        annotation_text=f"τ_pick = {pick_threshold:.2f}",
        annotation_position="top right",
        row=4,
        col=1,
    )

    for r in (1, 2, 3, 4):
        if p_true is not None and np.isfinite(p_true):
            fig.add_vline(x=float(p_true), line_width=2.3, line_dash="dot", line_color="#f59e0b", row=r, col=1)
        if s_true is not None and np.isfinite(s_true):
            fig.add_vline(x=float(s_true), line_width=2.3, line_dash="dot", line_color="#22c55e", row=r, col=1)
        if np.isfinite(p_pred):
            fig.add_vline(x=float(p_pred), line_width=2.1, line_dash="dash", line_color="#ef4444", row=r, col=1)
        if np.isfinite(s_pred):
            fig.add_vline(x=float(s_pred), line_width=2.1, line_dash="dash", line_color="#3b82f6", row=r, col=1)

    fig.update_yaxes(title_text="Probability", range=[-0.03, 1.05], row=4, col=1)
    fig.update_xaxes(title_text="Time from Window Start (seconds)", row=4, col=1)

    for r in (1, 2, 3, 4):
        fig.update_xaxes(gridcolor="rgba(128,128,128,0.18)", zeroline=False, row=r, col=1)
        fig.update_yaxes(gridcolor="rgba(128,128,128,0.18)", zeroline=False, row=r, col=1)
        if x_range is not None:
            fig.update_xaxes(range=x_range, row=r, col=1)

    fig.update_layout(
        height=720,
        margin=dict(l=55, r=25, t=42, b=95),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(128,128,128,0.06)",
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.12, yanchor="top", x=0.5, xanchor="center"),
    )
    return fig


@st.cache_data(show_spinner=False)
def load_stead_test_predictions() -> Optional[pd.DataFrame]:
    p = TAB_DIR / "ssm_ssl_100_stead_test_predictions.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def compute_cached_stead_tolerances(sweep_tau: float) -> pd.DataFrame:
    df_preds = load_stead_test_predictions()
    if df_preds is None:
        return pd.DataFrame()
    tol_rows = []
    for tol_s in (0.10, 0.20, 0.50):
        mt = compute_comprehensive_metrics(df_preds, event_threshold=sweep_tau, tolerance_s=tol_s, n_bootstrap=20)
        tol_rows.append({
            "Pick Tolerance": f"±{tol_s:.2f} s (±{int(tol_s*100)} samples @ 100 Hz)",
            "P Precision": mt["p_precision"],
            "P Recall": mt["p_recall_0p5s"],
            "P F1": mt["p_f1"],
            "P MAE (s)": mt["p_mae_s"],
            "P MedAE (s)": mt["p_medae_s"],
            "S Precision": mt["s_precision"],
            "S Recall": mt["s_recall_0p5s"],
            "S F1": mt["s_f1"],
            "S MAE (s)": mt["s_mae_s"],
            "S MedAE (s)": mt["s_medae_s"],
        })
    return pd.DataFrame(tol_rows)


def style_curated_df(df: pd.DataFrame, max_cols: List[str], min_cols: List[str], fmt: Dict[str, str]):
    styler = df.style.format(fmt, na_rep="—")
    valid_max = [c for c in max_cols if c in df.columns]
    valid_min = [c for c in min_cols if c in df.columns]
    if valid_max:
        styler = styler.highlight_max(subset=valid_max, props="font-weight: 700; background-color: rgba(34, 197, 94, 0.22);")
    if valid_min:
        styler = styler.highlight_min(subset=valid_min, props="font-weight: 700; background-color: rgba(56, 189, 248, 0.22);")
    return styler


# ---------------------------------------------------------------------------
# Sidebar Configuration
# ---------------------------------------------------------------------------
samples_meta, samples_wavs = load_bundled_samples()

with st.sidebar:
    st.markdown("## 🌍 SeisSSM & LoRA")
    st.caption(
        "**Self-Supervised Seismic Event Detection & Phase Picking Across STEAD and INSTANCE**\n\n"
        "Muhammad Atif Ahmed (`CS116/2026`) · NED University"
    )
    st.divider()

    source_mode = st.radio(
        "1. Waveform Input Source",
        options=["Held-Out Benchmark Test Traces", "Upload Custom Waveform (.npy / .npz / .csv)"],
        index=0,
    )

    active_wav: Optional[np.ndarray] = None
    active_meta: dict = {}
    active_trace_key: str = ""
    upload_notes: List[str] = []
    upload_error: Optional[str] = None

    if source_mode == "Held-Out Benchmark Test Traces":
        if not samples_meta:
            st.error("Bundled sample file `demo_samples/heldout_test_waveforms.npz` not found.")
        else:
            domain_filter = st.selectbox(
                "Filter Dataset / Case Type",
                options=[
                    f"All {len(samples_meta)} Held-Out Traces (Incl. Failure Cases)",
                    "STEAD_10K (60 s In-Domain Test)",
                    "INSTANCE (120 s Unseen Italian Stations)",
                    "Failure Cases Only (Error Analysis)",
                ],
            )
            filtered = [
                m for m in samples_meta
                if domain_filter.startswith("All")
                or (domain_filter.startswith("STEAD") and m["dataset"] == "STEAD")
                or (domain_filter.startswith("INSTANCE") and m["dataset"] == "INSTANCE")
                or (domain_filter.startswith("Failure") and "[Failure Case]" in m["label"])
            ]
            labels_map = {m["label"]: m for m in filtered}
            chosen_label = st.selectbox(
                f"Select Real Held-Out Test Trace ({len(samples_meta)} Unique Stations)",
                options=list(labels_map.keys()),
            )
            active_meta = labels_map[chosen_label]
            active_wav = samples_wavs[active_meta["id"]]
            active_trace_key = active_meta["id"]

            buf = io.BytesIO()
            np.save(buf, active_wav)
            st.download_button(
                "⬇️ Export Trace as .npy (for Upload Test)",
                data=buf.getvalue(),
                file_name=f"{active_meta['id']}_100Hz_ZNE.npy",
                mime="application/octet-stream",
                width="stretch",
            )
    else:
        up_file = st.file_uploader(
            "Upload 3-Channel (Z, N, E) Waveform",
            type=["npy", "npz", "csv"],
            help="2D numeric array (3, L) or (L, 3); CSV time/index columns are stripped automatically.",
        )
        input_fs = st.number_input(
            "Input Sampling Rate (Hz — auto-resampled to 100 Hz)",
            min_value=10.0,
            max_value=1000.0,
            value=100.0,
            step=10.0,
        )
        col_gt1, col_gt2 = st.columns(2)
        gt_p = col_gt1.number_input("Optional True P (s)", min_value=0.0, max_value=600.0, value=0.0, step=0.1)
        gt_s = col_gt2.number_input("Optional True S (s)", min_value=0.0, max_value=600.0, value=0.0, step=0.1)
        if up_file is not None:
            raw_bytes = up_file.getvalue()
            try:
                parsed_wav, upload_notes = parse_and_validate_upload(raw_bytes, up_file.name, float(input_fs))
                active_wav = parsed_wav
                h_digest = hashlib.md5(raw_bytes).hexdigest()[:12]
                active_trace_key = f"upload_{h_digest}_{input_fs:g}"
                active_meta = {
                    "id": up_file.name,
                    "label": f"Uploaded: {up_file.name}",
                    "dataset": "Custom Upload",
                    "category": "unknown",
                    "station": "Custom / Uncalibrated",
                    "p_arrival_s": float(gt_p) if gt_p > 0 else None,
                    "s_arrival_s": float(gt_s) if gt_s > 0 else None,
                }
            except Exception as exc:
                upload_error = str(exc)

    st.divider()
    default_idx = 1 if active_meta.get("dataset") == "INSTANCE" else 0
    selected_model_label = st.selectbox(
        "2. Select Trained Model Checkpoint (.pt)",
        options=list(MODEL_REGISTRY.keys()),
        index=default_idx,
    )
    st.caption(MODEL_REGISTRY[selected_model_label]["desc"])

    model_obj, cal_ev_thresh, saved_ckpt_metrics, param_info = load_trained_model(selected_model_label)

    st.divider()
    st.markdown("**3. Post-Processing & Plot Zoom (Cached — Instant)**")
    ev_threshold = st.slider(
        "Event Detection Threshold (τ_ev)",
        min_value=0.10,
        max_value=0.95,
        value=float(round(cal_ev_thresh, 2)),
        step=0.01,
        help=f"Validation-calibrated threshold stored in checkpoint: {cal_ev_thresh:.3f}",
    )
    pick_threshold = st.slider(
        "Phase Peak Confidence Threshold (τ_pick)",
        min_value=0.10,
        max_value=0.85,
        value=0.30,
        step=0.05,
    )
    zoom_pad_s = st.slider(
        "Zoom to Picks (±s margin; 0 = Full Window)",
        min_value=0,
        max_value=30,
        value=5,
        step=1,
    )
    run_all_compare = st.checkbox("Compare All Models Side-by-Side", value=True)

# ---------------------------------------------------------------------------
# Header, Safety Disclaimer Banner & Main Tabs
# ---------------------------------------------------------------------------
st.title("Self-Supervised Seismic Event Detection & Phase Picking Workbench")
st.warning(
    "**Research Prototype — Not for Operational or Safety-Critical Use:** "
    "Models were trained strictly on `100 Hz` local earthquake velocity/counts waveforms (`STEAD_10K` & Italian `INSTANCE`). "
    "Out-of-distribution recordings—such as uncalibrated regional networks (e.g., Pakistani stations), strong-motion accelerometers, "
    "teleseismic distances, or non-tectonic sources—can trigger false detections or inaccurate picks without local validation.",
    icon="⚠️",
)

tab_live, tab_introspect, tab_benchmarks, tab_arch = st.tabs([
    "Live Inference",
    "Pooling & Features",
    "Results",
    "Architecture",
])

# ===========================================================================
# TAB 1: LIVE INFERENCE & MULTI-MODEL COMPARISON
# ===========================================================================
with tab_live:
    if upload_error is not None:
        st.error(f"**Upload Validation Failed:** {upload_error}")
    elif active_wav is None:
        st.info("Upload a `.npy`, `.npz`, or `.csv` 3-component waveform in the sidebar (or switch to Held-Out Benchmark Test Traces).")
    else:
        for note in upload_notes:
            st.info(note)
        if active_meta.get("dataset") == "Custom Upload":
            st.warning(
                "**Out-of-Distribution Notice:** Custom uploaded trace has no domain calibration; "
                "thresholds below reflect STEAD/INSTANCE validation statistics."
            )

        fwd = cached_forward_pass(selected_model_label, active_trace_key, active_wav)
        res = extract_picks_from_cached(fwd, pick_threshold=pick_threshold)
        is_eq_pred = res["event_score"] >= ev_threshold
        p_true = active_meta.get("p_arrival_s")
        s_true = active_meta.get("s_arrival_s")

        regime_str = describe_regime(selected_model_label, active_meta.get("dataset", "Custom"), cal_ev_thresh)
        meta_bits = [
            f"**Dataset:** `{active_meta.get('dataset', 'N/A')}` (`{res['duration_s']:.0f} s @ 100 Hz`)",
            f"**Regime:** `{regime_str}`",
            f"**Ground Truth:** `{active_meta.get('category', 'unknown')}`",
        ]
        if active_meta.get("station"):
            meta_bits.append(f"**Station:** `{active_meta['station']}`")
        if active_meta.get("magnitude") is not None and np.isfinite(active_meta["magnitude"]):
            meta_bits.append(f"**Mag:** `M {active_meta['magnitude']:.1f}`")
        if active_meta.get("snr_db") is not None and np.isfinite(active_meta["snr_db"]):
            meta_bits.append(f"**SNR:** `{active_meta['snr_db']:.1f} dB`")
        st.markdown(" · ".join(meta_bits))

        # 4 Theme-Neutral KPI Cards (Shows both ±0.1s and ±0.5s tolerances, fits cleanly at 1280px!)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            verdict = "EARTHQUAKE" if is_eq_pred else "NOISE"
            c1.metric(
                "Window Classification",
                verdict,
                delta=f"Prob {res['event_score']:.4f} (τ={ev_threshold:.2f})",
                delta_color="off",
                delta_arrow="off",
            )
            if active_meta.get("category") in ("earthquake_local", "noise"):
                gt_is_eq = active_meta["category"] == "earthquake_local"
                ok = is_eq_pred == gt_is_eq
                b_cls = "badge-ok" if ok else "badge-err"
                txt = "✓ Matches Ground Truth" if ok else "✗ False Alarm / Missed Event"
                st.markdown(f'<span class="{b_cls}">{txt}</span>', unsafe_allow_html=True)

        with c2:
            p_str = f"{res['p_pred_s']:.2f} s" if np.isfinite(res["p_pred_s"]) else "No Peak"
            if p_true is not None and np.isfinite(p_true) and np.isfinite(res["p_pred_s"]):
                p_err = res["p_pred_s"] - float(p_true)
                c2.metric(
                    "Predicted P Arrival",
                    p_str,
                    delta=f"{p_err:+.3f} s (True {p_true:.2f} s)",
                    delta_color="off",
                    delta_arrow="off",
                )
                st.markdown(tolerance_badge_html(abs(p_err), res["p_conf"]), unsafe_allow_html=True)
            else:
                c2.metric("Predicted P Arrival", p_str, delta=f"Conf {res['p_conf']:.2f}", delta_color="off", delta_arrow="off")
                if active_meta.get("category") == "noise":
                    ok_n = not np.isfinite(res["p_pred_s"])
                    st.markdown(
                        f'<span class="{"badge-noise" if ok_n else "badge-err"}">'
                        f'{"✓ No Spurious P Peak" if ok_n else "✗ False P Peak on Noise"}</span>',
                        unsafe_allow_html=True,
                    )

        with c3:
            s_str = f"{res['s_pred_s']:.2f} s" if np.isfinite(res["s_pred_s"]) else "No Peak"
            if s_true is not None and np.isfinite(s_true) and np.isfinite(res["s_pred_s"]):
                s_err = res["s_pred_s"] - float(s_true)
                c3.metric(
                    "Predicted S Arrival",
                    s_str,
                    delta=f"{s_err:+.3f} s (True {s_true:.2f} s)",
                    delta_color="off",
                    delta_arrow="off",
                )
                st.markdown(tolerance_badge_html(abs(s_err), res["s_conf"]), unsafe_allow_html=True)
            else:
                note = "Unannotated S" if (active_meta.get("category") == "earthquake_local" and s_true is None) else f"Conf {res['s_conf']:.2f}"
                c3.metric("Predicted S Arrival", s_str, delta=note, delta_color="off", delta_arrow="off")
                if active_meta.get("category") == "noise" and np.isfinite(res["s_pred_s"]):
                    st.markdown('<span class="badge-err">✗ False S Peak on Noise</span>', unsafe_allow_html=True)

        with c4:
            rt_factor = (res["duration_s"] * 1000.0) / max(res["latency_ms"], 0.1)
            dev_str = "GPU" if next(model_obj.parameters()).is_cuda else "CPU"
            c4.metric(
                f"{dev_str} Latency (B=1)",
                f"{res['latency_ms']:.1f} ms",
                delta=f"{rt_factor:,.0f}× Real-Time",
                delta_color="off",
                delta_arrow="off",
                help="Pure unbatched (B=1) model(x) forward pass on this machine. Report's 9.47 ms/trace was measured batched (B=16) on Tesla T4 GPU.",
            )
            st.markdown(
                f'<span class="badge-noise">Trainable: {param_info["trainable"]:,} ({param_info["trainable_pct"]}%)</span>',
                unsafe_allow_html=True,
            )

        x_zoom = compute_zoom_range(res, active_meta, float(zoom_pad_s))
        fig_wave = make_seismogram_figure(
            res,
            active_meta,
            model_name=selected_model_label.split(" — ")[0],
            pick_threshold=pick_threshold,
            x_range=x_zoom,
        )
        st.plotly_chart(fig_wave, width="stretch")
        st.caption(
            "**Line Guide:** Dotted **Amber** = Analyst True P · Dotted **Green** = Analyst True S · "
            "Dashed **Red** = Predicted P · Dashed **Blue** = Predicted S. "
            "Set **Zoom to Picks (±s)** to `0` in the sidebar to view the entire `60 s / 120 s` window."
        )

        if run_all_compare:
            st.subheader("Side-by-Side Checkpoint Comparison on This Waveform")
            st.caption(
                "*Note: Results on a single waveform are illustrative anecdotes, not statistical benchmarks—individual traces "
                "(including the bundled `[Failure Case]` examples) can favor or penalize any model. See the **Results** tab "
                "for full dataset benchmarks (`N = 1,503` STEAD; `N = 1,816` INSTANCE).* "
                "Notice each checkpoint's evaluation regime and validation-calibrated detection threshold `τ_ev`."
            )
            compare_keys = [
                "SeisSSM + SSL (100% STEAD) — Proposed Primary",
                "SeisSSM + Rank-8 LoRA (10% INSTANCE) — Adapted",
                "SeisSSM Scratch (100% STEAD)",
                "SeisSSM + SSL (10% STEAD Budget)",
                "SeisCNN Scratch (100% STEAD Baseline)",
                "PhaseNet-Scratch (100% STEAD U-Net Baseline)",
            ]
            rows_cmp = []
            tr_ds = active_meta.get("dataset", "Custom")
            for mk in compare_keys:
                _, th_i, _, pc_i = load_trained_model(mk)
                fwd_i = fwd if mk == selected_model_label else cached_forward_pass(mk, active_trace_key, active_wav)
                r_i = extract_picks_from_cached(fwd_i, pick_threshold=pick_threshold)
                p_err_s = (
                    abs(r_i["p_pred_s"] - float(p_true))
                    if (p_true is not None and np.isfinite(p_true) and np.isfinite(r_i["p_pred_s"]))
                    else np.nan
                )
                s_err_s = (
                    abs(r_i["s_pred_s"] - float(s_true))
                    if (s_true is not None and np.isfinite(s_true) and np.isfinite(r_i["s_pred_s"]))
                    else np.nan
                )
                rows_cmp.append({
                    "Model Checkpoint": mk.split(" — ")[0],
                    "Regime & Cal. τ_ev": describe_regime(mk, tr_ds, th_i),
                    "EQ Prob": float(r_i["event_score"]),
                    "Detected?": "Yes (EQ)" if r_i["event_score"] >= th_i else "No (Noise)",
                    "Pred P (s)": float(r_i["p_pred_s"]) if np.isfinite(r_i["p_pred_s"]) else np.nan,
                    "|P Error| (s)": float(p_err_s) if np.isfinite(p_err_s) else np.nan,
                    "P ≤0.1s / ≤0.5s": (
                        f"{'✓' if p_err_s <= 0.10 else '✗'} / {'✓' if p_err_s <= 0.50 else '✗'}"
                        if np.isfinite(p_err_s) else "—"
                    ),
                    "Pred S (s)": float(r_i["s_pred_s"]) if np.isfinite(r_i["s_pred_s"]) else np.nan,
                    "|S Error| (s)": float(s_err_s) if np.isfinite(s_err_s) else np.nan,
                    "S ≤0.1s / ≤0.5s": (
                        f"{'✓' if s_err_s <= 0.10 else '✗'} / {'✓' if s_err_s <= 0.50 else '✗'}"
                        if np.isfinite(s_err_s) else "—"
                    ),
                    "Latency (ms)": float(r_i["latency_ms"]),
                })
            st.dataframe(
                pd.DataFrame(rows_cmp),
                width="stretch",
                hide_index=True,
                column_config={
                    "EQ Prob": st.column_config.NumberColumn("EQ Prob", format="%.4f"),
                    "Pred P (s)": st.column_config.NumberColumn("Pred P (s)", format="%.2f s"),
                    "|P Error| (s)": st.column_config.NumberColumn("|P Error| (s)", format="%.3f s"),
                    "Pred S (s)": st.column_config.NumberColumn("Pred S (s)", format="%.2f s"),
                    "|S Error| (s)": st.column_config.NumberColumn("|S Error| (s)", format="%.3f s"),
                    "Latency (ms)": st.column_config.NumberColumn("Latency (ms)", format="%.1f ms"),
                },
            )

# ===========================================================================
# TAB 2: EVENTHEAD POOLING & ENCODER BOTTLENECK ACTIVATIONS
# ===========================================================================
with tab_introspect:
    st.subheader("EventHead Attention-Pooling Weights & Encoder Bottleneck Activations")
    st.markdown(
        "`SeismicEncoder` (`SeisSSM` or `SeisCNN`) maps each `60 s` (`6,000`-sample) waveform into `375` bottleneck "
        "tokens (`160 ms` per token, `d_model = 64`), over which `EventHead` computes scalar attention-pooling weights $w_t$."
    )
    if active_wav is not None and upload_error is None:
        attn, bmap, win_dur_s = extract_introspection_features(model_obj, active_wav)
        if attn is not None and bmap is not None:
            t_tokens = np.linspace(0, win_dur_s, len(attn))
            fig_int = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.12,
                row_heights=[0.38, 0.62],
                subplot_titles=(
                    "EventHead Attention-Pooling Weights w_t Across 375 Bottleneck Tokens",
                    f"Encoder Bottleneck Activation Map z ∈ ℝ^(64 × 375) — {selected_model_label.split(' — ')[0]}",
                ),
            )
            fig_int.add_trace(
                go.Scatter(
                    x=t_tokens, y=attn, mode="lines",
                    fill="tozeroy", fillcolor="rgba(168, 85, 247, 0.22)",
                    line=dict(color="#a855f7", width=2.2),
                    name="Pooling Weight w_t",
                ),
                row=1, col=1,
            )
            fig_int.add_trace(
                go.Heatmap(
                    x=t_tokens, y=np.arange(bmap.shape[0]), z=np.clip(bmap, -3.0, 3.0),
                    colorscale="RdBu_r", colorbar=dict(title="z act.", len=0.55, y=0.28),
                    name="Encoder Features",
                ),
                row=2, col=1,
            )
            fig_int.update_xaxes(title_text="Window Time (seconds)", gridcolor="rgba(128,128,128,0.18)", row=2, col=1)
            fig_int.update_xaxes(gridcolor="rgba(128,128,128,0.18)", row=1, col=1)
            fig_int.update_yaxes(title_text="Weight", gridcolor="rgba(128,128,128,0.18)", row=1, col=1)
            fig_int.update_yaxes(title_text="Channel (0–63)", row=2, col=1)
            fig_int.update_layout(
                height=540,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(128,128,128,0.06)",
                margin=dict(l=55, r=30, t=45, b=45),
                showlegend=False,
            )
            st.plotly_chart(fig_int, width="stretch")
        else:
            st.info("`PhaseNet-Scratch` uses global max-pooling rather than `attn_pool`; select `SeisSSM` or `SeisCNN` to inspect `w_t` and `z`.")

    if (FIG_DIR / "fig2_ssl_pretraining.png").exists():
        st.divider()
        st.subheader("STEAD-Only Masked Waveform Reconstruction Pretraining (`35%` 1.0 s Spans)")
        st.image(str(FIG_DIR / "fig2_ssl_pretraining.png"), width="stretch")

# ===========================================================================
# TAB 3: DATASET-LEVEL CURVES, MULTI-TOLERANCE METRICS & CURATED TABLES
# ===========================================================================
with tab_benchmarks:
    b_sub0, b_sub1, b_sub2, b_sub3, b_sub4 = st.tabs([
        "Interactive ROC / PR & ±0.1s Tolerances",
        "1. STEAD & Label Budgets",
        "2. Exp 1 — Zero-Shot INSTANCE",
        "3. Exp 2 — LoRA vs Full FT",
        "4. SNR & Hardware Cost",
    ])

    with b_sub0:
        st.subheader("Dataset-Level Threshold Sweep, ROC / PR Curves & Multi-Tolerance Accuracy (`N = 1,503` STEAD Test)")
        df_preds = load_stead_test_predictions()
        if df_preds is not None:
            col_sw1, col_sw2 = st.columns([1, 2])
            sweep_tau = col_sw1.slider(
                "Sweep Dataset Event Threshold τ_ev",
                min_value=0.05, max_value=0.95, value=0.37, step=0.01,
            )
            y_true = df_preds["is_event"].to_numpy().astype(int)
            y_score = df_preds["event_score"].to_numpy()
            y_hat = (y_score >= sweep_tau).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_hat, labels=[0, 1]).ravel()
            col_sw2.markdown(
                f"**Operating Point (`τ_ev = {sweep_tau:.2f}` on `N = 1,503`):** "
                f"Accuracy = `{accuracy_score(y_true, y_hat)*100:.2f}%` · "
                f"EQ F1 = `{f1_score(y_true, y_hat):.4f}` · "
                f"`TN = {tn}` · `FP = {fp}` · `FN = {fn}` · `TP = {tp}`"
            )

            fpr, tpr, _ = roc_curve(y_true, y_score)
            prec_c, rec_c, _ = precision_recall_curve(y_true, y_score)
            cur_fpr = fp / max(1, fp + tn)
            cur_tpr = tp / max(1, tp + fn)
            cur_prec = tp / max(1, tp + fp)

            fig_curves = make_subplots(
                rows=1, cols=2,
                subplot_titles=(
                    f"ROC Curve (AUC = {roc_auc_score(y_true, y_score):.4f})",
                    f"Precision–Recall Curve (PR-AUC = {average_precision_score(y_true, y_score):.4f})",
                ),
            )
            fig_curves.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", line=dict(color="#38bdf8", width=2.4), name="ROC"), row=1, col=1)
            fig_curves.add_trace(go.Scatter(x=[cur_fpr], y=[cur_tpr], mode="markers", marker=dict(color="#f59e0b", size=12, symbol="star"), name=f"τ={sweep_tau:.2f}"), row=1, col=1)
            fig_curves.add_trace(go.Scatter(x=rec_c, y=prec_c, mode="lines", line=dict(color="#22c55e", width=2.4), name="PR"), row=1, col=2)
            fig_curves.add_trace(go.Scatter(x=[cur_tpr], y=[cur_prec], mode="markers", marker=dict(color="#f59e0b", size=12, symbol="star"), showlegend=False), row=1, col=2)
            fig_curves.update_xaxes(title_text="False Positive Rate", gridcolor="rgba(128,128,128,0.18)", row=1, col=1)
            fig_curves.update_yaxes(title_text="True Positive Rate (Recall)", gridcolor="rgba(128,128,128,0.18)", row=1, col=1)
            fig_curves.update_xaxes(title_text="Earthquake Recall", gridcolor="rgba(128,128,128,0.18)", row=1, col=2)
            fig_curves.update_yaxes(title_text="Earthquake Precision", gridcolor="rgba(128,128,128,0.18)", row=1, col=2)
            fig_curves.update_layout(
                height=360,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(128,128,128,0.06)",
                margin=dict(l=50, r=25, t=45, b=45),
            )
            st.plotly_chart(fig_curves, width="stretch")

            st.markdown("**Dataset-Level Phase-Picking Accuracy Across Strict vs. Standard Tolerances (`SeisSSM + SSL`, `N = 1,503`)**")
            df_tol = compute_cached_stead_tolerances(float(round(sweep_tau, 2)))
            st.dataframe(
                df_tol.style.format({
                    c: "{:.4f}" for c in df_tol.columns if c != "Pick Tolerance"
                }),
                width="stretch",
                hide_index=True,
            )

    with b_sub1:
        if (TAB_DIR / "stead_in_domain_results.csv").exists():
            raw_stead = pd.read_csv(TAB_DIR / "stead_in_domain_results.csv")
            cur_stead = raw_stead[[
                "exp_id", "label_budget_pct", "train_traces", "det_accuracy", "det_eq_f1", "det_pr_auc",
                "p_f1", "p_mae_s", "p_medae_s", "s_f1", "s_mae_s", "s_medae_s",
            ]].rename(columns={
                "exp_id": "Experiment ID", "label_budget_pct": "Budget (%)", "train_traces": "Train Traces",
                "det_accuracy": "Det Acc", "det_eq_f1": "EQ F1", "det_pr_auc": "PR-AUC",
                "p_f1": "P F1 (±0.5s)", "p_mae_s": "P MAE (s)", "p_medae_s": "P MedAE (s)",
                "s_f1": "S F1 (±0.5s)", "s_mae_s": "S MAE (s)", "s_medae_s": "S MedAE (s)",
            })
            st.markdown("**Curated `STEAD_10K` Test Benchmark (`N = 1,503`)** — *Green = Best Accuracy/F1, Blue = Lowest Error*")
            st.dataframe(
                style_curated_df(
                    cur_stead,
                    max_cols=["Det Acc", "EQ F1", "PR-AUC", "P F1 (±0.5s)", "S F1 (±0.5s)"],
                    min_cols=["P MAE (s)", "P MedAE (s)", "S MAE (s)", "S MedAE (s)"],
                    fmt={
                        "Det Acc": "{:.4f}", "EQ F1": "{:.4f}", "PR-AUC": "{:.4f}",
                        "P F1 (±0.5s)": "{:.4f}", "P MAE (s)": "{:.3f}", "P MedAE (s)": "{:.3f}",
                        "S F1 (±0.5s)": "{:.4f}", "S MAE (s)": "{:.3f}", "S MedAE (s)": "{:.3f}",
                    },
                ),
                width="stretch",
                hide_index=True,
            )
            with st.expander("View Raw 42-Column CSV Export (Incl. Bootstrap CIs & Confusion Matrices)"):
                st.dataframe(raw_stead, width="stretch", hide_index=True)

        col_f1, col_f2 = st.columns(2)
        if (FIG_DIR / "fig4_label_budget_ablation.png").exists():
            col_f1.image(str(FIG_DIR / "fig4_label_budget_ablation.png"), caption="Label-Budget Ablation (10%, 25%, 100% STEAD)", width="stretch")
        if (FIG_DIR / "fig5_confusion_and_residuals.png").exists():
            col_f2.image(str(FIG_DIR / "fig5_confusion_and_residuals.png"), caption="SeisSSM+SSL Test Confusion Matrix & Arrival Residuals", width="stretch")

    with b_sub2:
        if (TAB_DIR / "instance_zeroshot_results.csv").exists():
            raw_zs = pd.read_csv(TAB_DIR / "instance_zeroshot_results.csv")
            cur_zs = raw_zs[[
                "exp_id", "det_accuracy", "det_eq_f1", "det_noise_f1", "det_pr_auc",
                "p_f1", "p_mae_s", "p_medae_s", "s_f1", "s_mae_s", "s_medae_s",
            ]].rename(columns={
                "exp_id": "Zero-Shot Model", "det_accuracy": "Det Acc", "det_eq_f1": "EQ F1",
                "det_noise_f1": "Noise F1", "det_pr_auc": "PR-AUC",
                "p_f1": "P F1 (±0.5s)", "p_mae_s": "P MAE (s)", "p_medae_s": "P MedAE (s)",
                "s_f1": "S F1 (±0.5s)", "s_mae_s": "S MAE (s)", "s_medae_s": "S MedAE (s)",
            })
            st.markdown("**Experiment 1 — Strict Zero-Shot Transfer (`STEAD → 120 s INSTANCE`, `N = 1,816` Across `87` Unseen Stations)**")
            st.dataframe(
                style_curated_df(
                    cur_zs,
                    max_cols=["Det Acc", "EQ F1", "Noise F1", "PR-AUC", "P F1 (±0.5s)", "S F1 (±0.5s)"],
                    min_cols=["P MAE (s)", "P MedAE (s)", "S MAE (s)", "S MedAE (s)"],
                    fmt={c: ("{:.3f}" if "MAE" in c or "MedAE" in c else "{:.4f}") for c in cur_zs.columns if c != "Zero-Shot Model"},
                ),
                width="stretch",
                hide_index=True,
            )
            st.info(
                "**Key Findings:** On 100% STEAD, `SeisCNN`/`PhaseNet-Scratch` slightly edge zero-shot P/S F1 (`0.786`/`0.778`), whereas "
                "`SeisSSM-Scratch` cuts cross-domain P/S MAE (`2.40 s / 2.69 s` vs `>4.1 s`). SSL hurts at 100% labels (`0.684` P F1) and "
                "helps only in the scarce 10% setting by curbing outlier MAE (`11.83 s → 3.94 s`, though P F1 is `0.542` vs `0.561`)."
            )
            with st.expander("View Raw Zero-Shot CSV Export"):
                st.dataframe(raw_zs, width="stretch", hide_index=True)

    with b_sub3:
        if (TAB_DIR / "instance_adaptation_results.csv").exists():
            raw_ad = pd.read_csv(TAB_DIR / "instance_adaptation_results.csv")
            eq_map = {1: "4 (4)", 5: "18 (18)", 10: "32 (30)"}
            cur_ad = raw_ad[[
                "exp_id", "adapt_budget_pct", "adapt_traces", "trainable_params", "trainable_pct",
                "det_eq_f1", "det_pr_auc", "p_f1", "p_mae_s", "p_medae_s", "s_f1", "s_mae_s", "s_medae_s",
            ]].copy()
            cur_ad.insert(3, "Quakes (S Picks)", cur_ad["adapt_budget_pct"].map(eq_map))
            cur_ad = cur_ad.rename(columns={
                "exp_id": "Run ID", "adapt_budget_pct": "Pool %", "adapt_traces": "Traces",
                "trainable_params": "Train Params", "trainable_pct": "Train %",
                "det_eq_f1": "EQ F1", "det_pr_auc": "PR-AUC",
                "p_f1": "P F1 (±0.5s)", "p_mae_s": "P MAE (s)", "p_medae_s": "P MedAE (s)",
                "s_f1": "S F1 (±0.5s)", "s_mae_s": "S MAE (s)", "s_medae_s": "S MedAE (s)",
            })
            st.markdown(
                "**Experiment 2 — Few-Shot Rank-8 LoRA (`51.4K` = `12.2%`) vs Full Fine-Tuning (`376.9K` = `100%`)**  \n"
                "*Full FT wins at 1% (`4` quakes), ties at 5% (`18` quakes), and LoRA matches/edges FT at 10% (`32` quakes, overlapping CIs), cutting P MAE >2× vs best 10K zero-shot.*"
            )
            st.dataframe(
                style_curated_df(
                    cur_ad,
                    max_cols=["EQ F1", "PR-AUC", "P F1 (±0.5s)", "S F1 (±0.5s)"],
                    min_cols=["Train Params", "P MAE (s)", "P MedAE (s)", "S MAE (s)", "S MedAE (s)"],
                    fmt={
                        "Train %": "{:.2f}%", "EQ F1": "{:.4f}", "PR-AUC": "{:.4f}",
                        "P F1 (±0.5s)": "{:.4f}", "P MAE (s)": "{:.3f}", "P MedAE (s)": "{:.3f}",
                        "S F1 (±0.5s)": "{:.4f}", "S MAE (s)": "{:.3f}", "S MedAE (s)": "{:.3f}",
                    },
                ),
                width="stretch",
                hide_index=True,
            )
            with st.expander("View Raw Adaptation CSV Export"):
                st.dataframe(raw_ad, width="stretch", hide_index=True)

        if (FIG_DIR / "fig7_instance_transfer_lora.png").exists():
            st.image(str(FIG_DIR / "fig7_instance_transfer_lora.png"), width="stretch")

    with b_sub4:
        col_s1, col_s2 = st.columns(2)
        if (TAB_DIR / "stead_snr_slice_analysis.csv").exists():
            col_s1.markdown("**SNR Quartile Error Stratification (`SeisSSM + SSL`)**")
            col_s1.dataframe(pd.read_csv(TAB_DIR / "stead_snr_slice_analysis.csv"), width="stretch", hide_index=True)
        if (TAB_DIR / "efficiency_profile.csv").exists():
            col_s2.markdown("**Model Size, Peak VRAM & Inference Latency Profile**")
            eff_df = pd.read_csv(TAB_DIR / "efficiency_profile.csv")[[
                "model_name", "total_params", "trainable_params", "param_size_mb",
                "peak_gpu_mem_mb", "gpu_batch16_per_trace_ms", "cpu_single_ms",
            ]].rename(columns={
                "model_name": "Model", "total_params": "Total Params", "trainable_params": "Train Params",
                "param_size_mb": "Size (MB)", "peak_gpu_mem_mb": "Peak VRAM (MB)",
                "gpu_batch16_per_trace_ms": "T4 B=16 (ms/tr)", "cpu_single_ms": "CPU B=1 (ms)",
            })
            col_s2.dataframe(eff_df, width="stretch", hide_index=True)
        if (FIG_DIR / "fig8_snr_slices_and_efficiency.png").exists():
            st.image(str(FIG_DIR / "fig8_snr_slices_and_efficiency.png"), width="stretch")

# ===========================================================================
# TAB 4: ARCHITECTURE & CHECKPOINT INSPECTOR
# ===========================================================================
with tab_arch:
    st.subheader("Model Architecture & Safe `.pt` Checkpoint Metadata (`weights_only=True`)")
    for cand in (ROOT_DIR / "report" / "fig0_architecture_overview.png", FIG_DIR / "fig0_architecture_overview.png"):
        if cand.exists():
            st.image(str(cand), caption="SeisSSM Multi-Scale Bidirectional Selective State-Space Architecture & LoRA Pipeline", width="stretch")
            break

    st.markdown(f"### Saved Test Metrics Inside `{MODEL_REGISTRY[selected_model_label]['file']}`")
    col_m1, col_m2 = st.columns([1, 1])
    with col_m1:
        st.json({
            "checkpoint_file": MODEL_REGISTRY[selected_model_label]["file"],
            "loaded_with_weights_only": True,
            "calibrated_event_threshold": round(cal_ev_thresh, 4),
            "parameter_counts": param_info,
            "confusion_matrix_TN_FP_FN_TP": saved_ckpt_metrics.get("confusion_matrix"),
        })
    with col_m2:
        clean_m = {k: v for k, v in saved_ckpt_metrics.items() if k != "confusion_matrix"}
        st.json(clean_m)
