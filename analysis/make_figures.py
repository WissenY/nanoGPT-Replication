#!/usr/bin/env python3
"""
make_figures.py — parse experiment logs and emit all report figures.

Academic-paper styling:
    - Serif typography with Computer Modern math
    - Cohesive muted palette (seaborn "deep")
    - Minimal spines (top / right removed)
    - Subtle dashed grids behind the data
    - 300 DPI for publication quality
    - Consistent sizing and annotation style

Reads logs from ./logs/ and writes PNGs to ./figures/.
Run from the directory containing this file:
    python make_figures.py

Requires: numpy, matplotlib
"""

import math
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

# ---------------------------------------------------------------
# Global style — academic / publication grade
# ---------------------------------------------------------------
mpl.rcParams.update({
    # Typography
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "legend.title_fontsize": 9.5,
    "figure.titlesize": 13,
    "figure.titleweight": "bold",

    # Axes
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#222222",
    "axes.labelcolor": "#111111",
    "axes.titlecolor": "#111111",
    "xtick.color": "#333333",
    "ytick.color": "#333333",

    # Ticks
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,

    # Grid — subtle, behind data
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#cccccc",
    "grid.linestyle": "--",
    "grid.linewidth": 0.45,
    "grid.alpha": 0.65,

    # Lines / markers
    "lines.linewidth": 1.8,
    "lines.markersize": 5,

    # Legend
    "legend.frameon": True,
    "legend.framealpha": 0.95,
    "legend.edgecolor": "#999999",
    "legend.fancybox": False,
    "legend.borderpad": 0.5,

    # Save
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})

# Academic palette — "deep" muted, colorblind-safe
PALETTE = {
    "blue":      "#4c72b0",
    "orange":    "#dd8452",
    "green":     "#55a868",
    "red":       "#c44e52",
    "purple":    "#8172b3",
    "brown":     "#937860",
    "pink":      "#da8bc3",
    "gray":      "#8c8c8c",
    "olive":     "#ccb974",
    "teal":      "#64b5cd",
    "navy":      "#2b4a71",
    "lightgray": "#cfcfcf",
}

# Sequential blue gradient for cumulative stacks (light → dark)
BLUES = ["#d0e1f2", "#9ec9e2", "#6baed6", "#2b6cb0"]

# ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
FIGS = ROOT / "figures"
FIGS.mkdir(exist_ok=True)

ITER_RE  = re.compile(r"^iter (\d+): loss ([\d.]+), time ([\d.]+)ms, mfu (-?[\d.]+)%")
STEP_RE  = re.compile(r"^step (\d+): train loss ([\d.]+), val loss ([\d.]+)")
TOK_RE   = re.compile(r"tokens per iteration will be: ([\d,]+)")
PPL_RE   = re.compile(r"Perplexity:\s+([\d.]+)")
VLOSS_RE = re.compile(r"Validation Loss:\s+([\d.]+)")

GPT2_VAL_LOSS   = 2.85
GPT2_PERPLEXITY = math.exp(GPT2_VAL_LOSS)


def parse(name):
    path = LOGS / name
    if not path.exists():
        print(f"  skip — {name} not found")
        return None
    iters, losses, times, mfus = [], [], [], []
    steps, train_l, val_l = [], [], []
    tokens = ppl = eval_vl = None
    for line in path.read_text(errors="replace").splitlines():
        if (m := ITER_RE.match(line)):
            iters.append(int(m.group(1)));   losses.append(float(m.group(2)))
            times.append(float(m.group(3))); mfus.append(float(m.group(4)))
        elif (m := STEP_RE.match(line)):
            steps.append(int(m.group(1)))
            train_l.append(float(m.group(2))); val_l.append(float(m.group(3)))
        elif (m := TOK_RE.search(line)):
            tokens = int(m.group(1).replace(",", ""))
        elif (m := PPL_RE.search(line)):
            ppl = float(m.group(1))
        elif (m := VLOSS_RE.search(line)):
            eval_vl = float(m.group(1))
    return {
        "iter":  np.array(iters),  "loss":  np.array(losses),
        "time":  np.array(times),  "mfu":   np.array(mfus),
        "step":  np.array(steps),  "train": np.array(train_l),
        "val":   np.array(val_l),  "tokens": tokens,
        "ppl":   ppl,              "eval_val_loss": eval_vl,
    }


def steady_time_ms(d):
    if d is None or len(d["time"]) <= 1:
        return float("nan")
    times = d["time"][1:]
    if len(times) == 0:
        return float("nan")
    med = np.median(times)
    clean = times[times < 3 * med]
    return float(np.median(clean) if len(clean) else med)


def steady_mfu(d):
    if d is None or len(d["mfu"]) <= 1:
        return float("nan")
    valid = d["mfu"][1:]
    valid = valid[valid > 0]
    return float(np.median(valid)) if len(valid) else float("nan")


def final_val(d):
    if d is None or len(d["val"]) == 0:
        return float("nan")
    return float(d["val"][-1])


def annotate_value(ax, x, y, text, **kwargs):
    defaults = dict(ha="center", va="bottom", fontsize=9, color="#111111")
    defaults.update(kwargs)
    ax.text(x, y, text, **defaults)


def style_ax(ax):
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(direction="out", length=4, width=0.9)


def save(fig, name):
    out = FIGS / name
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out.relative_to(ROOT)}")


# ==============================================================
# Figure 3.1 — GPU vs CPU
# ==============================================================
def fig_3_1():
    print("Figure 3.1 — GPU vs CPU")
    cpu, gpu = parse("exp_3.1_cpu.log"), parse("exp_3.1_gpu.log")
    if cpu is None or gpu is None: return
    cpu_t, gpu_t = steady_time_ms(cpu), steady_time_ms(gpu)
    speedup = cpu_t / gpu_t

    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    bars = ax.bar(
        ["CPU", "GPU"], [cpu_t, gpu_t],
        color=[PALETTE["gray"], PALETTE["blue"]],
        edgecolor="#222222", linewidth=0.8, width=0.55,
    )
    ax.set_yscale("log")
    ax.set_ylabel("Time per iteration (ms, log scale)")
    ax.set_title("Figure 3.1 — CPU vs GPU training speed")
    for b, v in zip(bars, [cpu_t, gpu_t]):
        annotate_value(ax, b.get_x() + b.get_width() / 2, v * 1.15,
                       f"{v:.1f} ms")
    ax.text(
        0.5, 0.88,
        rf"GPU delivers ${speedup:.0f}\times$ speedup",
        transform=ax.transAxes, ha="center", va="center",
        fontsize=11, color=PALETTE["navy"], style="italic",
    )
    ax.grid(axis="x", visible=False)
    style_ax(ax)
    fig.tight_layout()
    save(fig, "fig_3.1_gpu_vs_cpu.png")


# ==============================================================
# Figure 3.2 — Vocabulary padding (nice numbers)
# ==============================================================
def fig_3_2():
    print("Figure 3.2 — Vocabulary padding")
    bad, nice = parse("exp_3.2_bad.log"), parse("exp_3.2_nice.log")
    if bad is None or nice is None: return
    bad_t, nice_t = steady_time_ms(bad), steady_time_ms(nice)
    ratio = bad_t / nice_t

    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    bars = ax.bar(
        [r"$V = 50257$" + "\n(unaligned)",
         r"$V = 50304$" + "\n(64-aligned)"],
        [bad_t, nice_t],
        color=[PALETTE["gray"], PALETTE["blue"]],
        edgecolor="#222222", linewidth=0.8, width=0.55,
    )
    ax.set_ylabel("Time per iteration (ms)")
    ax.set_title("Figure 3.2 — Vocabulary padding and tensor-core alignment")
    for b, v in zip(bars, [bad_t, nice_t]):
        annotate_value(ax, b.get_x() + b.get_width() / 2, v * 1.015,
                       f"{v:.1f} ms")
    ax.text(
        0.5, 0.88,
        rf"Padding to a multiple of 64 yields ${ratio:.2f}\times$ speedup",
        transform=ax.transAxes, ha="center", va="center",
        fontsize=10.5, color=PALETTE["navy"], style="italic",
    )
    ax.grid(axis="x", visible=False)
    style_ax(ax)
    fig.tight_layout()
    save(fig, "fig_3.2_nice_numbers.png")


# ==============================================================
# Figure 3.3 — Flash Attention
# ==============================================================
def fig_3_3():
    print("Figure 3.3 — Flash Attention")
    manual, flash = parse("exp_3.3_manual.log"), parse("exp_3.3_flash.log")
    if manual is None or flash is None: return
    m_t, f_t = steady_time_ms(manual), steady_time_ms(flash)
    m_mfu, f_mfu = steady_mfu(manual), steady_mfu(flash)
    ratio = m_t / f_t

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    pal = [PALETTE["gray"], PALETTE["blue"]]
    cats = ["Manual", "FlashAttention"]

    bars = axes[0].bar(cats, [m_t, f_t], color=pal,
                       edgecolor="#222222", linewidth=0.8, width=0.55)
    axes[0].set_ylabel("Time per iteration (ms)")
    axes[0].set_title(rf"(a) Latency — ${ratio:.2f}\times$ speedup")
    for b, v in zip(bars, [m_t, f_t]):
        annotate_value(axes[0], b.get_x() + b.get_width()/2, v * 1.015, f"{v:.1f}")

    bars2 = axes[1].bar(cats, [m_mfu, f_mfu], color=pal,
                        edgecolor="#222222", linewidth=0.8, width=0.55)
    axes[1].set_ylabel("Model FLOPs Utilization (%)")
    axes[1].set_title(f"(b) MFU — +{f_mfu - m_mfu:.0f} pp improvement")
    for b, v in zip(bars2, [m_mfu, f_mfu]):
        annotate_value(axes[1], b.get_x() + b.get_width()/2, v + 1, f"{v:.1f}%")

    for ax in axes:
        ax.grid(axis="x", visible=False)
        style_ax(ax)
    fig.suptitle("Figure 3.3 — FlashAttention vs manual self-attention",
                 y=1.02)
    fig.tight_layout()
    save(fig, "fig_3.3_flash_attention.png")


# ==============================================================
# Figure 3.4a — Batch size sweep
# ==============================================================
def fig_3_4a():
    print("Figure 3.4a — Batch-size sweep")
    sizes = [2, 4, 8, 12, 16, 24, 32, 48]
    rows = []
    for bs in sizes:
        d = parse(f"exp_3.4a_bs{bs}.log")
        if d is None: continue
        t = steady_time_ms(d)
        if not np.isfinite(t) or d["tokens"] is None: continue
        rows.append((bs, t, d["tokens"] / (t / 1000)))
    if not rows: return
    bs_arr, t_arr, tps_arr = map(np.array, zip(*rows))
    best = int(np.argmax(tps_arr))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))

    axes[0].plot(bs_arr, t_arr, "o-", color=PALETTE["blue"],
                 markerfacecolor="white", markeredgewidth=1.4, markersize=7)
    axes[0].set_xlabel(r"Batch size $B$")
    axes[0].set_ylabel("Time per iteration (ms)")
    axes[0].set_title("(a) Latency")

    axes[1].plot(bs_arr, tps_arr / 1000, "o-", color=PALETTE["green"],
                 markerfacecolor="white", markeredgewidth=1.4, markersize=7)
    axes[1].plot(bs_arr[best], tps_arr[best] / 1000, marker="*",
                 markersize=18, color=PALETTE["red"],
                 markeredgecolor="#222222", markeredgewidth=0.6,
                 linestyle="none",
                 label=rf"Peak: $B={bs_arr[best]}$, "
                       rf"{tps_arr[best]/1000:.0f}k tok/s")
    axes[1].set_xlabel(r"Batch size $B$")
    axes[1].set_ylabel(r"Throughput ($10^3$ tokens / s)")
    axes[1].set_title("(b) Throughput")
    axes[1].legend(loc="lower right", title="Saturation")

    for ax in axes:
        style_ax(ax)
    fig.suptitle("Figure 3.4a — Batch-size sweep on RTX 6000 Ada",
                 y=1.02)
    fig.tight_layout()
    save(fig, "fig_3.4a_batch_size.png")


# ==============================================================
# Figure 3.4b — Learning-rate sweep
# ==============================================================
def fig_3_4b():
    print("Figure 3.4b — Learning-rate sweep")
    lrs = [("1e-4", 1e-4), ("3e-4", 3e-4), ("6e-4", 6e-4),
           ("1e-3", 1e-3), ("3e-3", 3e-3)]
    rows = []
    for label, val in lrs:
        d = parse(f"exp_3.4b_lr{label}.log")
        if d is None: continue
        fv = final_val(d)
        if not np.isfinite(fv):
            print(f"  warn — exp_3.4b_lr{label}.log has no val data, skipping")
            continue
        rows.append((val, fv, label))
    if not rows: return
    rows.sort()
    xs  = np.array([r[0] for r in rows])
    ys  = np.array([r[1] for r in rows])
    lbl = [r[2] for r in rows]

    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    ax.plot(xs, ys, "-", color=PALETTE["blue"], lw=1.6)
    ax.plot(xs, ys, "o", color=PALETTE["blue"],
            markerfacecolor="white", markeredgewidth=1.5, markersize=7)
    for x, y, tag in zip(xs, ys, lbl):
        ax.annotate(tag, (x, y), textcoords="offset points",
                    xytext=(0, 11), ha="center", fontsize=9,
                    color=PALETTE["navy"])
    best_idx = int(np.argmin(ys))
    ax.scatter([xs[best_idx]], [ys[best_idx]], marker="D",
               s=85, color=PALETTE["red"], edgecolor="#222222",
               linewidth=0.6, zorder=5,
               label=rf"Best: $\eta={lbl[best_idx]}$ "
                     rf"(val {ys[best_idx]:.3f})")
    ax.set_xscale("log")
    ax.set_xlabel(r"Learning rate $\eta$ (log scale)")
    ax.set_ylabel("Final validation loss (after 50 iterations)")
    ax.set_title("Figure 3.4b — Learning-rate sweep")
    ax.legend(loc="upper right")
    style_ax(ax)
    fig.tight_layout()
    save(fig, "fig_3.4b_lr_sweep.png")


# ==============================================================
# Figure 3.5 — Mixed precision
# ==============================================================
def fig_3_5():
    print("Figure 3.5 — Precision")
    fp32, bf16 = parse("exp_3.5_fp32.log"), parse("exp_3.5_bf16.log")
    if fp32 is None or bf16 is None: return
    f_t, b_t = steady_time_ms(fp32), steady_time_ms(bf16)
    f_mfu, b_mfu = steady_mfu(fp32), steady_mfu(bf16)
    ratio = f_t / b_t

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    pal = [PALETTE["gray"], PALETTE["blue"]]
    cats = ["fp32", "bf16"]

    bars = axes[0].bar(cats, [f_t, b_t], color=pal,
                       edgecolor="#222222", linewidth=0.8, width=0.55)
    axes[0].set_ylabel("Time per iteration (ms)")
    axes[0].set_title(rf"(a) Latency — ${ratio:.2f}\times$ speedup")
    for b, v in zip(bars, [f_t, b_t]):
        annotate_value(axes[0], b.get_x() + b.get_width()/2, v * 1.015, f"{v:.1f}")

    bars2 = axes[1].bar(cats, [f_mfu, b_mfu], color=pal,
                        edgecolor="#222222", linewidth=0.8, width=0.55)
    axes[1].set_ylabel("Model FLOPs Utilization (%)")
    axes[1].set_title(f"(b) MFU — +{b_mfu - f_mfu:.0f} pp improvement")
    for b, v in zip(bars2, [f_mfu, b_mfu]):
        annotate_value(axes[1], b.get_x() + b.get_width()/2, v + 1, f"{v:.1f}%")

    for ax in axes:
        ax.grid(axis="x", visible=False)
        style_ax(ax)
    fig.suptitle("Figure 3.5 — Single vs mixed precision (fp32 vs bf16)",
                 y=1.02)
    fig.tight_layout()
    save(fig, "fig_3.5_precision.png")


# ==============================================================
# Figure 3.6 — LR scheduler
# ==============================================================
def fig_3_6():
    print("Figure 3.6 — LR scheduler")
    const, cos = parse("exp_3.6_constant.log"), parse("exp_3.6_cosine.log")
    if const is None or cos is None: return

    fig, ax = plt.subplots(figsize=(7.8, 4.6))

    if len(const["iter"]):
        ax.plot(const["iter"], const["loss"], "-",
                color=PALETTE["red"], alpha=0.18, lw=1.0)
    if len(cos["iter"]):
        ax.plot(cos["iter"], cos["loss"], "-",
                color=PALETTE["blue"], alpha=0.18, lw=1.0)

    if len(const["step"]):
        ax.plot(const["step"], const["val"], "o-",
                color=PALETTE["red"], label="Constant",
                markerfacecolor="white", markeredgewidth=1.4, markersize=6)
    if len(cos["step"]):
        ax.plot(cos["step"], cos["val"], "s-",
                color=PALETTE["blue"], label="Cosine decay",
                markerfacecolor="white", markeredgewidth=1.4, markersize=6)

    if len(const["step"]) and len(cos["step"]):
        gap = float(const["val"][-1] - cos["val"][-1])
        ax.annotate(
            f"cosine ends {gap:.2f} lower",
            xy=(cos["step"][-1], cos["val"][-1]),
            xytext=(cos["step"][-1] - 160,
                    (const["val"][-1] + cos["val"][-1]) / 2 + 0.18),
            ha="center", fontsize=9, color=PALETTE["navy"],
            arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9),
        )

    ax.set_xlabel(r"Iteration $t$")
    ax.set_ylabel("Validation loss")
    ax.set_title("Figure 3.6 — Constant vs cosine learning-rate schedule")
    ax.legend(loc="upper right", title="Schedule")
    style_ax(ax)
    fig.tight_layout()
    save(fig, "fig_3.6_lr_scheduler.png")


# ==============================================================
# Figure 3.7 — Weight initialization
# ==============================================================
def fig_3_7():
    print("Figure 3.7 — Weight initialization")
    runs = [
        ("exp_3.7_default.log", r"GPT-2 default ($\sigma = 0.02$)",
         PALETTE["blue"],  "o"),
        ("exp_3.7_xavier.log",  "Xavier / Glorot",
         PALETTE["green"], "s"),
        ("exp_3.7_large.log",   r"Large ($\sigma = 1.0$, diverges)",
         PALETTE["red"],   "^"),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    plotted = False
    for name, label, color, marker in runs:
        d = parse(name)
        if d is None or len(d["step"]) == 0: continue
        ax.plot(d["step"], d["val"], marker=marker, linestyle="-",
                label=label, color=color,
                markerfacecolor="white", markeredgewidth=1.4, markersize=6.5)
        ax.annotate(f"{float(d['val'][-1]):.2f}",
                    (float(d["step"][-1]), float(d["val"][-1])),
                    textcoords="offset points", xytext=(9, 0),
                    color=color, fontsize=9, va="center", fontweight="bold")
        plotted = True
    if not plotted:
        plt.close(fig); return
    ax.set_xlabel(r"Iteration $t$")
    ax.set_ylabel("Validation loss (log scale)")
    ax.set_yscale("log")
    ax.set_title("Figure 3.7 — Effect of weight initialization")
    ax.legend(loc="lower left", title="Init scheme")
    ax.margins(x=0.13)
    style_ax(ax)
    fig.tight_layout()
    save(fig, "fig_3.7_initialization.png")


# ==============================================================
# Figure 4 — Cumulative optimization stack
# ==============================================================
def fig_4():
    print("Figure 4 — Optimization stack")
    runs = [
        ("exp_4_baseline.log", "A: Baseline"),
        ("exp_4_compile.log",  r"B: $+$ torch.compile"),
        ("exp_4_tf32.log",     r"C: $+$ TF32 matmul"),
        ("exp_4_autotune.log", r"D: $+$ max-autotune"),
    ]
    parsed = [(label, parse(name)) for name, label in runs]
    times = [steady_time_ms(d) if d else float("nan") for _, d in parsed]
    mfus  = [steady_mfu(d)     if d else float("nan") for _, d in parsed]
    labels = [lab for lab, _ in parsed]
    if not any(np.isfinite(times)): return
    baseline = times[0]
    speedups = [baseline / t if np.isfinite(t) else float("nan") for t in times]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0))

    bars = axes[0].barh(labels, times, color=BLUES,
                        edgecolor="#222222", linewidth=0.8)
    axes[0].set_xlabel("Time per iteration (ms, lower is better)")
    axes[0].set_title("(a) Latency")
    axes[0].invert_yaxis()
    xmax = max(times) * 1.25
    for b, t, s in zip(bars, times, speedups):
        axes[0].text(t + max(times) * 0.015, b.get_y() + b.get_height()/2,
                     rf"{t:.1f} ms  (${s:.2f}\times$)",
                     va="center", fontsize=9.5)
    axes[0].set_xlim(0, xmax)

    bars2 = axes[1].barh(labels, mfus, color=BLUES,
                         edgecolor="#222222", linewidth=0.8)
    axes[1].set_xlabel("Model FLOPs Utilization (%)")
    axes[1].set_title("(b) MFU")
    axes[1].invert_yaxis()
    xmax2 = max(mfus) * 1.18
    for b, m in zip(bars2, mfus):
        axes[1].text(m + max(mfus) * 0.015, b.get_y() + b.get_height()/2,
                     f"{m:.1f}%", va="center", fontsize=9.5)
    axes[1].set_xlim(0, xmax2)

    for ax in axes:
        ax.grid(axis="y", visible=False)
        style_ax(ax)
    fig.suptitle(
        rf"Figure 4 — Cumulative optimization stack "
        rf"(end-to-end ${speedups[-1]:.2f}\times$, "
        rf"final MFU {mfus[-1]:.0f}%)",
        y=1.02,
    )
    fig.tight_layout()
    save(fig, "fig_4_optimization_stack.png")


# ==============================================================
# Figure 5 — Final model evaluation (full long-run trajectory)
# ==============================================================
def fig_5():
    print("Figure 5 — Final model")
    d = parse("long_run.log")
    if d is None or len(d["val"]) == 0:
        print("  long_run.log missing or has no val data"); return

    val_loss = float(d["val"][-1])       # last eval point (step 100000)
    ppl = math.exp(val_loss)

    fig, axes = plt.subplots(
        1, 3, figsize=(14.5, 4.9),
        gridspec_kw={"width_ratios": [2.4, 1, 1]},
    )

    # ---------- (a) Full training trajectory ----------
    iters  = d["iter"]
    losses = d["loss"]
    # Drop first 5 post-resume iterations (compile / warmup spikes)
    if len(iters) > 10:
        mask = iters > (iters.min() + 4)
        iters, losses = iters[mask], losses[mask]

    # Moving average for the trend line
    window = min(500, max(50, len(losses) // 200))
    if len(losses) >= window:
        kernel = np.ones(window) / window
        smooth = np.convolve(losses, kernel, mode="valid")
        smooth_x = iters[window - 1:]
    else:
        smooth, smooth_x = losses, iters

    # Decimate raw line for faster rendering
    stride = max(1, len(iters) // 2500)
    axes[0].plot(
        iters[::stride], losses[::stride],
        color=PALETTE["blue"], alpha=0.15, lw=0.5,
        label="Train loss (raw)",
    )
    axes[0].plot(
        smooth_x, smooth,
        color=PALETTE["navy"], lw=1.8,
        label=rf"Train loss ({window}-iter MA)",
    )
    if len(d["step"]):
        axes[0].plot(
            d["step"], d["val"], "D-",
            color=PALETTE["red"], markersize=4,
            markerfacecolor="white", markeredgewidth=1.1,
            lw=1.1, label="Val loss (every 1000 iter)",
        )
    axes[0].set_xlabel(r"Iteration $t$")
    axes[0].set_ylabel("Loss")
    axes[0].set_title(
        rf"(a) Training trajectory (iter {int(iters.min()):,}"
        rf" $\to$ {int(iters.max()):,})"
    )
    axes[0].legend(loc="upper right", fontsize=8.5)

    # ---------- (b) Val loss vs GPT-2 ----------
    pal = [PALETTE["blue"], PALETTE["gray"]]
    cats = ["Ours\n(100K iter)", "GPT-2 124M\n(~600K iter)"]
    bars = axes[1].bar(cats, [val_loss, GPT2_VAL_LOSS], color=pal,
                       edgecolor="#222222", linewidth=0.8, width=0.55)
    axes[1].set_ylabel("Validation loss")
    axes[1].set_title("(b) Val loss vs GPT-2")
    for b, v in zip(bars, [val_loss, GPT2_VAL_LOSS]):
        annotate_value(axes[1], b.get_x() + b.get_width()/2, v + 0.04,
                       f"{v:.3f}")
    axes[1].set_ylim(0, max(val_loss, GPT2_VAL_LOSS) * 1.25)

    # ---------- (c) Perplexity vs GPT-2 ----------
    bars2 = axes[2].bar(cats, [ppl, GPT2_PERPLEXITY], color=pal,
                        edgecolor="#222222", linewidth=0.8, width=0.55)
    axes[2].set_ylabel("Perplexity (lower is better)")
    axes[2].set_title("(c) Perplexity vs GPT-2")
    for b, v in zip(bars2, [ppl, GPT2_PERPLEXITY]):
        annotate_value(axes[2], b.get_x() + b.get_width()/2, v + 0.35,
                       f"{v:.2f}")
    axes[2].set_ylim(0, max(ppl, GPT2_PERPLEXITY) * 1.22)

    for ax in axes[1:]:
        ax.grid(axis="x", visible=False)
    for ax in axes:
        style_ax(ax)
    fig.suptitle(
        rf"Figure 5 — GPT-2 124M training on OpenWebText: "
        rf"final val loss ${val_loss:.3f}$, perplexity ${ppl:.2f}$ "
        rf"(100K iter, $\sim$17% of GPT-2's 600K-iter budget)",
        y=1.02, fontsize=11.5,
    )
    fig.tight_layout()
    save(fig, "fig_5_final_eval.png")


# ==============================================================
# Figure B — MFU summary across all experiments
# ==============================================================
def fig_summary_mfu():
    print("Figure B — MFU summary")
    runs = [
        ("3.1 GPU baseline",        "exp_3.1_gpu.log",      "3"),
        (r"3.2 $V = 50257$",        "exp_3.2_bad.log",      "3"),
        (r"3.2 $V = 50304$",        "exp_3.2_nice.log",     "3"),
        ("3.3 manual attention",    "exp_3.3_manual.log",   "3"),
        ("3.3 FlashAttention",      "exp_3.3_flash.log",    "3"),
        ("3.5 fp32",                "exp_3.5_fp32.log",     "3"),
        ("3.5 bf16",                "exp_3.5_bf16.log",     "3"),
        ("4 Baseline",              "exp_4_baseline.log",   "4"),
        (r"4 $+$ torch.compile",    "exp_4_compile.log",    "4"),
        (r"4 $+$ TF32",             "exp_4_tf32.log",       "4"),
        (r"4 $+$ max-autotune",     "exp_4_autotune.log",   "4"),
    ]
    rows = []
    for label, name, sec in runs:
        d = parse(name)
        if d is None: continue
        rows.append((label, steady_mfu(d), sec))
    if not rows: return
    labels = [r[0] for r in rows]
    mfus   = [r[1] for r in rows]
    secs   = [r[2] for r in rows]
    colors = [PALETTE["teal"] if s == "3" else PALETTE["navy"] for s in secs]

    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    bars = ax.barh(labels, mfus, color=colors,
                   edgecolor="#222222", linewidth=0.8)
    ax.set_xlabel("Model FLOPs Utilization (%)")
    ax.set_title("Figure B — MFU across all Section 3 and 4 experiments")
    ax.invert_yaxis()
    for b, m in zip(bars, mfus):
        ax.text(m + max(mfus) * 0.012, b.get_y() + b.get_height()/2,
                f"{m:.1f}%", va="center", fontsize=9)
    ax.set_xlim(0, max(mfus) * 1.18)
    ax.legend(
        handles=[
            Patch(facecolor=PALETTE["teal"], edgecolor="#222222",
                  label="Section 3 — isolated ablations"),
            Patch(facecolor=PALETTE["navy"], edgecolor="#222222",
                  label="Section 4 — cumulative stack"),
        ],
        loc="lower right",
    )
    ax.grid(axis="y", visible=False)
    style_ax(ax)
    fig.tight_layout()
    save(fig, "fig_bonus_mfu_summary.png")


def main():
    print("Generating academic-style figures...\n")
    fig_3_1()
    fig_3_2()
    fig_3_3()
    fig_3_4a()
    fig_3_4b()
    fig_3_5()
    fig_3_6()
    fig_3_7()
    fig_4()
    fig_5()
    fig_summary_mfu()
    print(f"\nDone — all figures written to {FIGS}")


if __name__ == "__main__":
    main()
