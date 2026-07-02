#!/usr/bin/env python3
"""Plot the SpMV study CSVs found in results/ into PNG charts.

Reads whichever of these exist and produces a matching figure:
  results/chunk_study.csv       -> results/chunk_study.png
  results/scheduling_study.csv  -> results/scheduling_study.png
  results/scaling_study.csv     -> results/scaling_study.png
  results/kernel_study.csv      -> results/kernel_study.png
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def read(name):
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return list(csv.DictReader(f))


def save(fig, name):
    out = os.path.join(RESULTS, name)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("->", out)


def plot_chunk(rows):
    xs = [int(r["chunk"]) for r in rows]
    ys = [float(r["gflops_mean"]) for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(xs, ys, "o-", color="#3d7eff")
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("CHUNK_SIZE")
    ax.set_ylabel("GFlop/s (mean)")
    ax.set_title("SpMV performance vs OpenMP chunk size")
    ax.grid(True, alpha=0.3)
    save(fig, "chunk_study.png")


def plot_scheduling(rows):
    labels = [r["schedule"] for r in rows]
    ys = [float(r["gflops_mean"]) for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, ys, color=["#8aa0b8", "#3d7eff", "#2c5fd0"])
    ax.set_ylabel("GFlop/s (mean)")
    ax.set_title("SpMV performance vs OpenMP schedule")
    for i, v in enumerate(ys):
        ax.text(i, v, f"{v:.1f}", ha="center", va="bottom")
    save(fig, "scheduling_study.png")


def plot_scaling(rows):
    xs = [int(r["threads"]) for r in rows]
    ys = [float(r["gflops_mean"]) for r in rows]
    base = ys[0] if ys else 1.0
    speedup = [v / base for v in ys]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(xs, ys, "o-", color="#3d7eff")
    a1.set_xlabel("threads"); a1.set_ylabel("GFlop/s (mean)")
    a1.set_title("Throughput"); a1.grid(True, alpha=0.3)
    a2.plot(xs, speedup, "o-", color="#2c5fd0", label="measured")
    a2.plot(xs, xs, "--", color="gray", label="ideal")
    a2.set_xlabel("threads"); a2.set_ylabel("speedup vs 1 thread")
    a2.set_title("Scaling"); a2.grid(True, alpha=0.3); a2.legend()
    save(fig, "scaling_study.png")


def plot_kernel(rows):
    labels = [r["kernel"] for r in rows]
    ys = [float(r["gflops_mean"]) for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, ys, color=["#8aa0b8", "#5a8fe6", "#2c5fd0"])
    ax.set_ylabel("GFlop/s (mean)")
    ax.set_title("SpMV kernel comparison")
    for i, v in enumerate(ys):
        ax.text(i, v, f"{v:.1f}", ha="center", va="bottom")
    save(fig, "kernel_study.png")


def main():
    import matplotlib.ticker  # noqa: F401  (used in plot_chunk)
    made = False
    for name, fn in [("chunk_study.csv", plot_chunk),
                     ("scheduling_study.csv", plot_scheduling),
                     ("scaling_study.csv", plot_scaling),
                     ("kernel_study.csv", plot_kernel)]:
        rows = read(name)
        if rows:
            fn(rows)
            made = True
    if not made:
        print("No results/*.csv found. Run the scripts in scripts/ first.")
        sys.exit(1)


if __name__ == "__main__":
    main()
