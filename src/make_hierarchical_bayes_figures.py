# -*- coding: utf-8 -*-
"""Figures for the hierarchical Bayesian posterior report."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT.parent / "报告归档"
OUT = ARCHIVE / "10_2026-12-11_层次贝叶斯后验分析"
HB = ROOT / "data" / "processed" / "audio" / "audio_hierarchical_bayes.json"
SCHEMES = ROOT / "data" / "processed" / "audio" / "audio_fusion_schemes_metrics.json"
BUCKETS = ["18-24", "25-29", "30-34", "35-40"]


def plot_overall(hb, schemes, out: Path):
    g = schemes["gender"]
    a = schemes["age"]
    methods = [
        ("Hierarchical", hb["hierarchical"]["gender"]["accuracy"], hb["hierarchical"]["age"]["mae"]),
        ("One-layer pool", hb["one_layer_pool"]["gender"]["accuracy"], hb["one_layer_pool"]["age"]["mae"]),
        ("Text", g["text"]["test"]["accuracy"], a["single_text"]["test"]["mae"]),
        ("Late T+F", g["late_text_face"]["test"]["accuracy"], a["late_text_face"]["test"]["mae"]),
        ("Attention", None, a["attention"]["test"]["mae"]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7))
    labels = [m[0] for m in methods]
    acc = [m[1] if m[1] is not None else np.nan for m in methods]
    mae = [m[2] for m in methods]
    axes[0].bar(labels, acc, color="#0CA678", width=0.6)
    axes[0].set_ylim(0.75, 1.02); axes[0].set_ylabel("Gender accuracy")
    axes[0].set_title("Gender (attention not evaluated)", fontsize=10)
    axes[1].bar(labels, mae, color="#7048E8", width=0.6)
    axes[1].set_ylim(0, 4.5); axes[1].set_ylabel("Age MAE (years)")
    axes[1].set_title("Age (lower is better)", fontsize=10)
    for ax in axes:
        ax.grid(axis="y", color="#E9ECEF", linewidth=0.8); ax.set_axisbelow(True)
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=7.8)
    for ax, vals in zip(axes, [acc, mae]):
        for i, v in enumerate(vals):
            if not np.isnan(v):
                ax.text(i, v + (0.006 if ax is axes[0] else 0.08), f"{v:.3f}",
                        ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "bayes_overall.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_examples(hb, out: Path):
    ex = hb["examples"][:3]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    x = np.arange(len(ex))
    pf = [e["p_female"] for e in ex]
    axes[0].bar(x, pf, color="#F06595", width=0.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([e["case_id"].replace("A-", "") for e in ex], rotation=15, fontsize=7.5)
    axes[0].set_ylim(0, 1.05); axes[0].set_ylabel("P(female | E)")
    axes[0].set_title("Gender posterior", fontsize=10)
    for i, v in enumerate(pf):
        axes[0].text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)
    bottom = np.zeros(len(ex))
    colors = ["#4C6EF5", "#748FFC", "#F59F00", "#F76707"]
    for j, b in enumerate(BUCKETS):
        vals = np.array([e[f"p_age_{b}"] for e in ex])
        axes[1].bar(x, vals, bottom=bottom, color=colors[j], label=b, width=0.5)
        bottom += vals
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([e["case_id"].replace("A-", "") for e in ex], rotation=15, fontsize=7.5)
    axes[1].set_ylim(0, 1.05); axes[1].set_ylabel("P(age | E)")
    axes[1].set_title("Age posterior", fontsize=10)
    axes[1].legend(fontsize=7.5, frameon=False, ncol=4, loc="upper center")
    for ax in axes:
        ax.grid(axis="y", color="#E9ECEF", linewidth=0.8); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "bayes_examples.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusions(hb, out: Path):
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2))
    mods = ["text", "face", "audio"]
    for col, m in enumerate(mods):
        cg = np.array(hb["confusion"][m]["gender"])
        im = axes[0, col].imshow(cg, cmap="Blues", vmin=0, vmax=1)
        axes[0, col].set_title(f"{m}: gender likelihood", fontsize=9)
        axes[0, col].set_xticks([0, 1]); axes[0, col].set_yticks([0, 1])
        axes[0, col].set_xticklabels(["M", "F"]); axes[0, col].set_yticklabels(["M", "F"])
        axes[0, col].set_xlabel("pred"); axes[0, col].set_ylabel("true")
        for i in range(2):
            for j in range(2):
                axes[0, col].text(j, i, f"{cg[i, j]:.2f}", ha="center", va="center",
                                  color="white" if cg[i, j] > .5 else "#1A1A1A", fontsize=8)
        ca = np.array(hb["confusion"][m]["age"])
        axes[1, col].imshow(ca, cmap="Oranges", vmin=0, vmax=1)
        axes[1, col].set_title(f"{m}: age likelihood", fontsize=9)
        axes[1, col].set_xticks(range(4)); axes[1, col].set_yticks(range(4))
        axes[1, col].set_xticklabels(BUCKETS, rotation=35, fontsize=7)
        axes[1, col].set_yticklabels(BUCKETS, fontsize=7)
        axes[1, col].set_xlabel("pred"); axes[1, col].set_ylabel("true")
        for i in range(4):
            for j in range(4):
                axes[1, col].text(j, i, f"{ca[i, j]:.2f}", ha="center", va="center",
                                  color="white" if ca[i, j] > .5 else "#1A1A1A", fontsize=6.5)
    fig.colorbar(im, ax=axes[0, :].tolist(), fraction=0.02, pad=0.02)
    fig.tight_layout()
    fig.savefig(out / "bayes_confusions.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hb = json.loads(HB.read_text(encoding="utf-8"))
    schemes = json.loads(SCHEMES.read_text(encoding="utf-8"))
    plot_overall(hb, schemes, OUT)
    plot_examples(hb, OUT)
    plot_confusions(hb, OUT)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
