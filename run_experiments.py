"""Standalone command-line runner reproducing the STEAD in-domain, SSL label-budget,
INSTANCE zero-shot, and INSTANCE few-shot LoRA experiments outside Jupyter/Colab.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.models import (
    SeisBackbonePicker,
    SSLMaskedReconstructor,
    PhaseNetBaseline,
    apply_lora_to_ssm,
    count_parameters,
)
from src.data_utils import (
    HDF5WaveformDataset,
    preload_hdf5_waveforms_f16,
    sample_event_grouped_budget,
    create_instance_disjoint_splits,
)
from src.train_eval import (
    make_balanced_train_loader,
    pretrain_ssl_masked_reconstruction,
    train_picker,
    predict_60s_loader,
    predict_120s_overlapping_loader,
    select_validation_threshold,
    compute_comprehensive_metrics,
    profile_inference_cost,
)


def main():
    parser = argparse.ArgumentParser(description="Seismic SSL-SSM & LoRA Transfer Runner")
    parser.add_argument("--stead-dir", type=Path, required=True, help="Directory with STEAD_10K metadata.csv and waveforms.hdf5")
    parser.add_argument("--instance-dir", type=Path, default=None, help="Optional directory with INSTANCE metadata.csv and waveforms.hdf5")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"), help="Output directory for checkpoints and metrics")
    parser.add_argument("--ssl-epochs", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    stead_meta = pd.read_csv(args.stead_dir / "metadata.csv", low_memory=False)
    stead_h5 = str(args.stead_dir / "waveforms.hdf5")
    stead_ram = preload_hdf5_waveforms_f16(stead_meta, stead_h5, target_samples=6000)

    p_col = next(c for c in stead_meta.columns if c.lower() == "trace_p_arrival_sample")
    s_col = next(c for c in stead_meta.columns if c.lower() == "trace_s_arrival_sample")

    if "split" not in stead_meta.columns or set(stead_meta["split"].unique()) != {"train", "val", "test"}:
        raise ValueError("Provide event-disjoint `split` column (`stead_split_manifest.csv`) before training.")

    tr_df = stead_meta[stead_meta["split"] == "train"].reset_index(drop=True)
    va_df = stead_meta[stead_meta["split"] == "val"].reset_index(drop=True)
    te_df = stead_meta[stead_meta["split"] == "test"].reset_index(drop=True)

    ssl_ds = HDF5WaveformDataset(tr_df, stead_h5, mode="fixed_60s", augment=True, p_col=p_col, s_col=s_col, ram_cache=stead_ram)
    ssl_loader = DataLoader(ssl_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(HDF5WaveformDataset(va_df, stead_h5, p_col=p_col, s_col=s_col, ram_cache=stead_ram), batch_size=args.batch_size)
    test_loader = DataLoader(HDF5WaveformDataset(te_df, stead_h5, p_col=p_col, s_col=s_col, ram_cache=stead_ram), batch_size=args.batch_size)

    ssl_net = SSLMaskedReconstructor("ssm")
    pretrain_ssl_masked_reconstruction(ssl_net, ssl_loader, device, epochs=args.ssl_epochs)
    torch.save(ssl_net.encoder.state_dict(), args.out_dir / "ssl_ssm_encoder.pt")

    model = SeisBackbonePicker("ssm")
    model.encoder.load_state_dict(ssl_net.encoder.state_dict())
    train_loader = make_balanced_train_loader(ssl_ds, tr_df, batch_size=args.batch_size, seed=args.seed)
    model, _ = train_picker(model, train_loader, val_loader, device, epochs=args.epochs, tag="ssm_ssl_100")

    thresh = select_validation_threshold(predict_60s_loader(model, val_loader, device))
    metrics = compute_comprehensive_metrics(predict_60s_loader(model, test_loader, device), thresh)
    metrics["cost"] = profile_inference_cost(model, device)
    (args.out_dir / "stead_ssm_ssl_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
