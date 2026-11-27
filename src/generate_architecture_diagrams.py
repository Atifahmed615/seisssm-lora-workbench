"""Generate clean 300-DPI schematic architecture and experimental pipeline figures
for the LaTeX report (Figure 1) and presentation deck.
"""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def draw_box(ax, x, y, w, h, title, subtitle="", facecolor="#edf2f4", edgecolor="#1d3557", title_color="#1d3557", fontsize=9.5):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.5, edgecolor=edgecolor, facecolor=facecolor, zorder=3
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                fontsize=fontsize - 1.5, color="#343a40", zorder=4)
    else:
        ax.text(x + w / 2, y + h * 0.50, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=title_color, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color="#1d3557", style="-|>", lw=1.5, ls="-"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle=style, color=color, lw=lw, linestyle=ls),
        zorder=2
    )


def generate_architecture_diagram(out_path: str | Path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13.5, 6.2), dpi=300)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    # Top banner: Stage A - Self-Supervised Pretraining & LoRA Protocol
    ax.text(7.0, 6.32, "SeisSSM Architecture: Masked SSL Pretraining (STEAD) & LoRA Adaptation (INSTANCE)",
            ha="center", va="center", fontsize=12, fontweight="bold", color="#0f172a")

    # Row 1: Main Forward Architecture
    draw_box(ax, 0.3, 3.3, 1.85, 1.45, "3-Ch Waveform", "Z, N, E @ 100 Hz\n(3 x 6000)", "#e0fbfc", "#006d77", "#006d77")
    draw_box(ax, 2.55, 3.3, 2.25, 1.45, "Multi-Scale 1D Stem", "Conv1D + GroupNorm\n6000->3000->750->375", "#dbeafe", "#1d3557", "#1d3557")
    draw_box(ax, 5.25, 3.15, 3.15, 1.75, "Bi-Selective SSM (x3)", "Forward + Backward S6\nParallel Scan O(log L)\n+ LoRA (r=8) in Projections", "#fef3c7", "#b45309", "#92400e")
    draw_box(ax, 8.85, 3.3, 2.25, 1.45, "Skip U-Decoder", "Linear Upsampling +\nMulti-Scale Conv Fusion", "#dbeafe", "#1d3557", "#1d3557")

    # Dual task heads
    draw_box(ax, 11.55, 4.25, 2.15, 1.05, "Phase Head", "Noise / P / S Probs\n(3 x 6000 @ 100 Hz)", "#dcfce7", "#15803d", "#166534")
    draw_box(ax, 11.55, 2.75, 2.15, 1.05, "Event Head", "Attn + Max Pool\nEarthquake Score p(e)", "#fce7f3", "#be185d", "#9d174d")

    draw_arrow(ax, 2.15, 4.02, 2.55, 4.02)
    draw_arrow(ax, 4.80, 4.02, 5.25, 4.02)
    draw_arrow(ax, 8.40, 4.02, 8.85, 4.02)
    draw_arrow(ax, 11.10, 4.35, 11.55, 4.72)
    draw_arrow(ax, 8.40, 3.45, 11.55, 3.25, color="#be185d")

    # Skip connection arc from Stem to Decoder
    ax.annotate(
        "Multi-scale skip connections (s0, s1, s2)",
        xy=(9.95, 4.78), xytext=(3.65, 5.48),
        ha="center", fontsize=8.5, color="#1d3557", fontweight="bold",
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.18", color="#1d3557", lw=1.3, ls="--")
    )
    draw_arrow(ax, 3.65, 4.75, 3.65, 5.38, ls="--", lw=1.2)

    # Bottom Row: Experimental Regimes (Pretraining, Zero-Shot, Few-Shot LoRA)
    draw_box(ax, 0.4, 0.55, 4.0, 1.65, "Stage 1: STEAD-Only Masked SSL",
             "Mask 35% contiguous 1.0 s spans on STEAD train\nIgnore all labels; reconstruct masked waveforms\nZero INSTANCE data exposure",
             "#f1f5f9", "#475569", "#1e293b", fontsize=9.0)
    draw_box(ax, 4.9, 0.55, 4.1, 1.65, "Stage 2: Controlled Supervised & Zero-Shot",
             "Fine-tune on 10%, 25%, 100% event-grouped STEAD\nEvaluate strict Zero-Shot on 120 s INSTANCE test\nvia overlapping 60 s Hann-blended windows",
             "#eff6ff", "#1d4ed8", "#1e3a8a", fontsize=9.0)
    draw_box(ax, 9.5, 0.55, 4.1, 1.65, "Stage 3: Few-Shot LoRA Adaptation",
             "Freeze stem, decoder & base SSM weights\nTrain rank-8 LoRA adapters + heads (~12% params)\non 1%, 5%, 10% disjoint INSTANCE adaptation pool",
             "#fffbeb", "#b45309", "#78350f", fontsize=9.0)

    draw_arrow(ax, 4.40, 1.38, 4.90, 1.38, color="#334155")
    draw_arrow(ax, 9.00, 1.38, 9.50, 1.38, color="#b45309")
    draw_arrow(ax, 2.40, 2.20, 6.40, 3.12, color="#475569", ls=":")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved architecture diagram:", out_path)


if __name__ == "__main__":
    generate_architecture_diagram("fig0_architecture_overview.png")
