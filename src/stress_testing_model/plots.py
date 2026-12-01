"""Figures (colour-blind-safe Okabe-Ito palette, thin lines, direct labels)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = {
    "baseline": "#0072B2",
    "adverse": "#E69F00",
    "severely_adverse": "#CC79A7",
    "custom": "#D55E00",
    "history": "#555555",
    "model": "#0072B2",
    "ar1": "#E69F00",
    "actual": "#222222",
}
LABELS = {
    "baseline": "Baseline",
    "adverse": "Adverse",
    "severely_adverse": "Severely adverse",
    "custom": "Your scenario",
}


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)


def fan_chart(panel: pd.DataFrame, index: pd.DatetimeIndex, results: dict, history: int = 40):
    """Delinquency history plus the 5-95% band and median under each scenario."""
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    hist = panel["delinq"].iloc[-history:]
    ax.plot(hist.index, hist, color=COLORS["history"], linewidth=1.6)
    for name, r in results.items():
        lv = r["levels"]
        lo, med, hi = (np.percentile(lv, p, axis=0) for p in (5, 50, 95))
        x = [hist.index[-1], *index]
        start = float(hist.iloc[-1])
        ax.fill_between(x, [start, *lo], [start, *hi], color=COLORS[name], alpha=0.14, linewidth=0)
        ax.plot(x, [start, *med], color=COLORS[name], linewidth=1.8)
        ax.annotate(
            LABELS[name],
            (index[-1], med[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            color="#222222",
            va="center",
            fontsize=9,
        )
    ax.set_ylabel("Card delinquency rate (%)")
    ax.set_title("Delinquency projection by scenario (median, 5-95% band)", loc="left", fontsize=11)
    ax.set_xlim(right=index[-1] + pd.DateOffset(months=14))
    _style(ax)
    fig.tight_layout()
    return fig


def loss_bars(summary: pd.DataFrame):
    """Cumulative nine-quarter loss as % of EAD with the 5-95% range."""
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    names = list(summary.index)
    ead = summary["ead"].to_numpy()
    med = summary["cum_loss_median"].to_numpy() / ead * 100
    lo = summary["cum_loss_p05"].to_numpy() / ead * 100
    hi = summary["cum_loss_p95"].to_numpy() / ead * 100
    ax.bar([LABELS[n] for n in names], med, color=[COLORS[n] for n in names], width=0.55)
    ax.errorbar(
        [LABELS[n] for n in names], med, yerr=[med - lo, hi - med], fmt="none", ecolor="#222222", capsize=4, linewidth=1
    )
    for i, m in enumerate(med):
        ax.text(i, hi[i] + 0.3, f"{m:.1f}%", ha="center", fontsize=9)
    ax.set_ylabel("9-quarter loss, % of EAD")
    ax.set_title("Cumulative loss by scenario (illustrative portfolio)", loc="left", fontsize=11)
    _style(ax)
    fig.tight_layout()
    return fig


def backtest_plot(fc: pd.DataFrame, window: tuple[str, str]):
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    ax.axvspan(pd.Timestamp(window[0]), pd.Timestamp(window[1]), color="#999999", alpha=0.15, linewidth=0)
    ax.plot(fc.index, fc["actual"], color=COLORS["actual"], linewidth=1.6, label="Actual")
    ax.plot(fc.index, fc["model"], color=COLORS["model"], linewidth=1.4, label="Macro model")
    ax.plot(fc.index, fc["ar1"], color=COLORS["ar1"], linewidth=1.4, label="AR(1) benchmark")
    ax.set_ylabel("Change in delinquency rate (pp)")
    ax.set_title("One-step conditional backtest (shaded: pandemic-support quarters)", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    fig.tight_layout()
    return fig


def reverse_stress_plot(curve: pd.DataFrame, threshold: float, severity: float | None):
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.plot(curve["severity"], curve["loss_pct_ead"], color=COLORS["severely_adverse"], linewidth=1.8)
    ax.axhline(threshold, color="#222222", linewidth=1, linestyle="--")
    ax.text(curve["severity"].iloc[0], threshold + 0.3, f"threshold {threshold:.0f}% of EAD", fontsize=9)
    if severity is not None:
        ax.plot([severity], [threshold], "o", color="#222222")
        ax.annotate(
            f"{severity:.2f}x severe", (severity, threshold), xytext=(8, -14), textcoords="offset points", fontsize=9
        )
    ax.set_xlabel("Severity (1.0 = severely adverse scenario)")
    ax.set_ylabel("9-quarter loss, % of EAD")
    ax.set_title("Reverse stress test (point estimate)", loc="left", fontsize=11)
    _style(ax)
    fig.tight_layout()
    return fig
