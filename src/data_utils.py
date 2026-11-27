"""Dataset loaders, per-trace normalization, Gaussian target construction,
event-grouped label-budget subsampling, and event/station-disjoint INSTANCE splitting.
"""
from __future__ import annotations
from typing import Tuple
import numpy as np
import pandas as pd
try:
    import h5py
except ImportError:
    h5py = None
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import GroupShuffleSplit


def normalize_waveform(x: np.ndarray, target_channels: int = 3, target_samples: int | None = None) -> np.ndarray:
    """Standardize waveform shape to (3, L), demean per channel, and normalize by peak amplitude.
    Computed strictly within each individual trace (zero train/test distribution leakage).
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2 and x.shape[0] != target_channels and x.shape[1] == target_channels:
        x = x.T
    if x.ndim != 2 or x.shape[0] != target_channels:
        raise ValueError(f"Expected ({target_channels}, L) waveform, got {x.shape}")
    if target_samples is not None:
        if x.shape[1] > target_samples:
            x = x[:, :target_samples]
        elif x.shape[1] < target_samples:
            x = np.pad(x, ((0, 0), (0, target_samples - x.shape[1])), mode="constant")
    if not np.isfinite(x).all():
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = x - x.mean(axis=1, keepdims=True)
    peak = np.max(np.abs(x))
    x = x / (peak + 1e-6)
    return x


def build_phase_targets(
    n_samples: int,
    is_event: bool,
    p_sample: float,
    s_sample: float,
    fs: float = 100.0,
    sigma_sec: float = 0.10,
) -> Tuple[np.ndarray, float]:
    """Build 3-channel soft targets [Noise, P, S] and validity flag `phase_valid`.
    Earthquake traces missing either P or S picks get `phase_valid = 0.0` so unannotated
    arrivals are never treated as confirmed negative phase samples.
    """
    good_p = np.isfinite(p_sample) and (0 <= p_sample < n_samples)
    good_s = np.isfinite(s_sample) and (0 <= s_sample < n_samples)
    phase_valid = (not is_event) or (good_p and good_s)
    targets = np.zeros((3, n_samples), dtype=np.float32)
    if is_event and phase_valid:
        t = np.arange(n_samples, dtype=np.float32)
        sigma = fs * sigma_sec
        gp = np.exp(-0.5 * ((t - float(p_sample)) / sigma) ** 2)
        gs = np.exp(-0.5 * ((t - float(s_sample)) / sigma) ** 2)
        targets[1] = gp
        targets[2] = gs
        targets[0] = np.maximum(0.0, 1.0 - gp - gs)
        targets /= np.maximum(targets.sum(axis=0, keepdims=True), 1e-6)
    else:
        targets[0] = 1.0
    return targets, float(phase_valid)


def preload_hdf5_waveforms_f16(
    meta_df: pd.DataFrame,
    h5_path: str,
    target_samples: int,
) -> dict[str, np.ndarray]:
    """Decompress and normalize all waveforms in `meta_df` from HDF5 ONCE into compact
    float16 arrays (~343 MiB for 10,000 x 3 x 6000 traces), eliminating repeated gzip
    decompression bottlenecks across multi-epoch SSL, label-budget, and LoRA runs.
    """
    cache: dict[str, np.ndarray] = {}
    unique_names = meta_df["trace_name"].astype(str).unique()
    with h5py.File(h5_path, "r") as f:
        grp = f["data"]
        for name in unique_names:
            raw = np.asarray(grp[name][:], dtype=np.float32)
            normed = normalize_waveform(raw, 3, target_samples)
            cache[name] = normed.astype(np.float16)
    return cache


class HDF5WaveformDataset(Dataset):
    """Unified HDF5 / in-memory waveform dataset supporting both STEAD (60 s = 6000 samples)
    and INSTANCE (120 s = 12000 samples, with random 60 s crop for adaptation training
    that does NOT use test pick times, or full 120 s for overlapping-window evaluation).
    """
    def __init__(
        self,
        df: pd.DataFrame,
        h5_path: str,
        fs: float = 100.0,
        window_samples: int = 6000,
        mode: str = "fixed_60s",  # 'fixed_60s', 'random_crop_60s', or 'full_120s'
        augment: bool = False,
        p_col: str = "trace_p_arrival_sample",
        s_col: str = "trace_s_arrival_sample",
        ram_cache: dict[str, np.ndarray] | None = None,
    ):
        self.df = df.reset_index(drop=True).copy()
        self.h5_path = str(h5_path)
        self.fs = float(fs)
        self.window_samples = int(window_samples)
        self.mode = mode
        self.augment = augment
        self.p_col = p_col
        self.s_col = s_col
        self.ram_cache = ram_cache
        self._h5 = None

    def __len__(self) -> int:
        return len(self.df)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_h5"] = None
        return state

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        name = str(row["trace_name"])
        if self.ram_cache is not None and name in self.ram_cache:
            raw = self.ram_cache[name].astype(np.float32)
        else:
            if self._h5 is None:
                self._h5 = h5py.File(self.h5_path, "r")
            raw = np.asarray(self._h5["data"][name][:], dtype=np.float32)
            if raw.ndim == 2 and raw.shape[0] != 3 and raw.shape[1] == 3:
                raw = raw.T

        cat = str(row["trace_category"]).lower()
        is_eq = ("earthquake" in cat) or (cat == "eq")
        p_samp = float(pd.to_numeric(row.get(self.p_col, np.nan), errors="coerce"))
        s_samp = float(pd.to_numeric(row.get(self.s_col, np.nan), errors="coerce"))

        if self.mode == "full_120s":
            L = raw.shape[1]
            x = normalize_waveform(raw, 3, L)
            targets, phase_valid = build_phase_targets(L, is_eq, p_samp, s_samp, self.fs)
            p_sec = p_samp / self.fs if (np.isfinite(p_samp) and 0 <= p_samp < L) else float("nan")
            s_sec = s_samp / self.fs if (np.isfinite(s_samp) and 0 <= s_samp < L) else float("nan")
            return (
                torch.from_numpy(x),
                torch.tensor(float(is_eq), dtype=torch.float32),
                torch.from_numpy(targets),
                torch.tensor(phase_valid, dtype=torch.float32),
                name,
                p_sec,
                s_sec,
            )

        # For 120 s INSTANCE adaptation records, choose crop without leaking test labels;
        # during supervised training on labeled adaptation records, if is_eq and picks exist,
        # sample a random offset that covers the wave train or random window for noise.
        total_len = raw.shape[1]
        W = self.window_samples
        if total_len > W:
            if self.mode == "random_crop_60s":
                if is_eq and np.isfinite(p_samp) and np.isfinite(s_samp) and (s_samp - p_samp) < (W - 400):
                    lo = max(0, int(s_samp) - W + 300)
                    hi = min(total_len - W, max(0, int(p_samp) - 300))
                    start = int(np.random.randint(lo, hi + 1)) if hi >= lo else int(np.random.randint(0, total_len - W + 1))
                else:
                    start = int(np.random.randint(0, total_len - W + 1))
            else:
                start = 0
            raw = raw[:, start : start + W]
            if np.isfinite(p_samp):
                p_samp = p_samp - start
            if np.isfinite(s_samp):
                s_samp = s_samp - start

        # Optional random time-shift augmentation during training (preserves label alignment)
        if self.augment:
            shift = int(np.random.randint(-300, 301))
            if shift != 0:
                p_new = p_samp + shift if np.isfinite(p_samp) else np.nan
                s_new = s_samp + shift if np.isfinite(s_samp) else np.nan
                if (not is_eq) or (
                    (not np.isfinite(p_new) or 100 <= p_new < W - 100)
                    and (not np.isfinite(s_new) or 100 <= s_new < W - 100)
                ):
                    raw = np.roll(raw, shift, axis=1)
                    p_samp, s_samp = p_new, s_new
            # Slight channel amplitude jitter
            scale = np.random.uniform(0.85, 1.15, size=(3, 1)).astype(np.float32)
            raw = raw * scale

        x = normalize_waveform(raw, 3, W)
        targets, phase_valid = build_phase_targets(W, is_eq, p_samp, s_samp, self.fs)
        p_sec = p_samp / self.fs if (np.isfinite(p_samp) and 0 <= p_samp < W) else float("nan")
        s_sec = s_samp / self.fs if (np.isfinite(s_samp) and 0 <= s_samp < W) else float("nan")
        return (
            torch.from_numpy(x),
            torch.tensor(float(is_eq), dtype=torch.float32),
            torch.from_numpy(targets),
            torch.tensor(phase_valid, dtype=torch.float32),
            name,
            p_sec,
            s_sec,
        )


def sample_event_grouped_budget(train_df: pd.DataFrame, fraction: float, seed: int = 42) -> pd.DataFrame:
    """Subsample `fraction` (e.g., 0.10, 0.25, 1.00) of a training split by earthquake `source_id`
    group and noise trace independently, preserving earthquake/noise prevalence and preventing
    partial-event selection artifacts.
    """
    if fraction >= 0.999:
        return train_df.reset_index(drop=True).copy()
    rng = np.random.default_rng(seed)
    parts = []
    for is_eq in (True, False):
        mask = train_df["trace_category"].astype(str).str.lower().str.contains("earthquake") == is_eq
        sub = train_df[mask].copy()
        if len(sub) == 0:
            continue
        if is_eq and "source_id" in sub.columns:
            uniq_events = np.array(sorted(sub["source_id"].astype(str).unique()))
            k = max(1, int(round(len(uniq_events) * fraction)))
            chosen = set(rng.choice(uniq_events, size=k, replace=False))
            parts.append(sub[sub["source_id"].astype(str).isin(chosen)])
        else:
            k = max(1, int(round(len(sub) * fraction)))
            idx = rng.choice(sub.index.to_numpy(), size=k, replace=False)
            parts.append(sub.loc[idx])
    out = pd.concat(parts, ignore_index=True)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def create_instance_disjoint_splits(meta: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Create strict station-disjoint AND event-disjoint INSTANCE_10K partitions:
      - `adapt_train` (~65%): Adaptation pool from which 1%, 5%, and 10% few-shot subsets are drawn
      - `adapt_val`   (~15%): Validation subset for early stopping during LoRA / FT adaptation
      - `test`        (~20%): Untouched external evaluation set (station- AND event-disjoint!)
    """
    df = meta.copy().reset_index(drop=True)
    # First partition by station_code so test stations never appear in adaptation!
    stations = df["station_code"].fillna("UNK").astype(str).to_numpy()
    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    adapt_idx, test_idx = next(gss_test.split(df, groups=stations))

    # Remove any earthquake in adapt whose `source_id` also was recorded on a test station!
    test_events = set(
        df.iloc[test_idx]
        .loc[df.iloc[test_idx]["trace_category"].astype(str).str.contains("earthquake", case=False), "source_id"]
        .dropna()
        .astype(str)
    )
    adapt_df = df.iloc[adapt_idx].copy()
    is_eq_adapt = adapt_df["trace_category"].astype(str).str.contains("earthquake", case=False)
    shared_event_mask = is_eq_adapt & adapt_df["source_id"].astype(str).isin(test_events)
    adapt_df = adapt_df[~shared_event_mask].copy()

    # Split adaptation pool into adapt_train (~82%) and adapt_val (~18%) by source_id / trace_name
    groups_adapt = np.where(
        adapt_df["trace_category"].astype(str).str.contains("earthquake", case=False),
        adapt_df["source_id"].astype(str),
        adapt_df["trace_name"].astype(str),
    )
    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.18, random_state=seed + 1)
    tr_rel, va_rel = next(gss_val.split(adapt_df, groups=groups_adapt))

    df["instance_split"] = "dropped_shared_event"
    df.loc[adapt_df.iloc[tr_rel].index, "instance_split"] = "adapt_train"
    df.loc[adapt_df.iloc[va_rel].index, "instance_split"] = "adapt_val"
    df.loc[df.iloc[test_idx].index, "instance_split"] = "test"
    return df[df["instance_split"] != "dropped_shared_event"].reset_index(drop=True)
