"""Plot combined sensitivity figure (Table 5 & Table 6) including FedGT."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "output" / "fedgt_paper"

# Table 5: Impact of Malicious Client Ratio (m)
RATIOS = ["10%", "20%", "30%", "40%"]
TABLE5 = {
    "BSRFL":  [0.7955, 0.7625, 0.6708, 0.5995],
    "FEDSSR": [0.7942, 0.7822, 0.7721, 0.7056],
    "RFED":   [0.7579, 0.7242, 0.6780, 0.6449],
    "RFLPA":  [0.7420, 0.6891, 0.6511, 0.6235],
    "FEDGT":  [0.7410, 0.7048, 0.6629, 0.5976],
}

# Table 6: Impact of Client Scalability (N)
CLIENTS = ["5", "10", "20", "50", "100"]
TABLE6 = {
    "BSRFL":  [0.7910, 0.7877, 0.7533, 0.6069, 0.2580],
    "FEDSSR": [0.7920, 0.7675, 0.7851, 0.7440, 0.6405],
    "RFED":   [0.7912, 0.7640, 0.7551, 0.5055, 0.2309],
    "RFLPA":  [0.7923, 0.7735, 0.6984, 0.5721, 0.5442],
    "FEDGT":  [0.7517, 0.7481, 0.6752, 0.5069, 0.3077],
}

# Preserve exact seaborn "deep" palette colors & markers from the original sensitivity.pdf,
# adding the 5th deep color (#8172B3) and diamond marker ('D') for FEDGT.
METHODS = ["BSRFL", "FEDSSR", "RFED", "RFLPA", "FEDGT"]
STYLES = {
    "BSRFL":  dict(color="#4C72B0", marker="o", markersize=8.5, zorder=3),
    "FEDSSR": dict(color="#DD8452", marker="s", markersize=8.5, zorder=6),
    "RFED":   dict(color="#55A868", marker="^", markersize=9.0, zorder=4),
    "RFLPA":  dict(color="#C44E52", marker="X", markersize=9.0, zorder=5),
    "FEDGT":  dict(color="#8172B3", marker="D", markersize=8.0, zorder=2),
}


def main():
    sns.set_theme(style="white", font="DejaVu Sans")
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 1.0,
        "xtick.color": "#262626",
        "ytick.color": "#262626",
        "text.color": "#1A1A1A",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.7, 3.78))

    x1 = list(range(len(RATIOS)))
    x2 = list(range(len(CLIENTS)))

    handles = []
    for method in METHODS:
        st = STYLES[method]
        (line,) = ax1.plot(
            x1, TABLE5[method],
            label=method,
            color=st["color"],
            marker=st["marker"],
            markersize=st["markersize"],
            markeredgecolor="white",
            markeredgewidth=1.0,
            linewidth=2.4,
            zorder=st["zorder"],
        )
        handles.append(line)
        ax2.plot(
            x2, TABLE6[method],
            label=method,
            color=st["color"],
            marker=st["marker"],
            markersize=st["markersize"],
            markeredgecolor="white",
            markeredgewidth=1.0,
            linewidth=2.4,
            zorder=st["zorder"],
        )

    # Left subplot: (a) Impact of Malicious Ratio
    ax1.set_xticks(x1)
    ax1.set_xticklabels(RATIOS, fontsize=11.5)
    ax1.set_yticks([0.60, 0.65, 0.70, 0.75, 0.80])
    ax1.set_yticklabels(["0.60", "0.65", "0.70", "0.75", "0.80"], fontsize=11.5)
    ax1.set_ylim(0.585, 0.808)
    ax1.set_xlim(-0.18, len(RATIOS) - 1 + 0.18)
    ax1.set_xlabel("Malicious Client Ratio", fontsize=12, fontweight="bold", labelpad=7)
    ax1.set_ylabel("Top-5 Accuracy", fontsize=12, fontweight="bold", labelpad=7)
    ax1.text(0.5, -0.28, "(a) Impact of Malicious Ratio", transform=ax1.transAxes,
             ha="center", va="top", fontsize=12.5)

    # Right subplot: (b) Impact of Client Scalability
    ax2.set_xticks(x2)
    ax2.set_xticklabels(CLIENTS, fontsize=11.5)
    ax2.set_yticks([0.4, 0.6, 0.8])
    ax2.set_yticklabels(["0.4", "0.6", "0.8"], fontsize=11.5)
    ax2.set_ylim(0.20, 0.825)
    ax2.set_xlim(-0.22, len(CLIENTS) - 1 + 0.22)
    ax2.set_xlabel("Number of Clients", fontsize=12, fontweight="bold", labelpad=7)
    ax2.set_ylabel("Top-5 Accuracy", fontsize=12, fontweight="bold", labelpad=7)
    ax2.text(0.5, -0.28, "(b) Impact of Client Scalability", transform=ax2.transAxes,
             ha="center", va="top", fontsize=12.5)

    for ax in (ax1, ax2):
        ax.grid(True, linestyle="--", linewidth=0.8, color="#D5D5D5", alpha=0.85, zorder=0)
        ax.tick_params(axis="both", which="both", length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#333333")
            spine.set_linewidth(1.0)

    fig.legend(
        handles, METHODS,
        loc="upper center",
        bbox_to_anchor=(0.515, 0.985),
        ncol=len(METHODS),
        frameon=False,
        fontsize=11.5,
        handlelength=2.1,
        columnspacing=1.25,
        handletextpad=0.5,
    )

    fig.subplots_adjust(left=0.11, right=0.985, top=0.87, bottom=0.25, wspace=0.33)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / "sensitivity_with_fedgt.pdf"
    png_path = OUT_DIR / "sensitivity_with_fedgt.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved:\n  {pdf_path}\n  {png_path}")


if __name__ == "__main__":
    main()
