"""Figure of the data-size experiment (runs B25, B50 and B, three seeds). CPU only, reads article_numbers.json.

    python fig_data_size.py      -> results/v7h/analysis/fig_data_size_3seeds.png
"""
import json

import pandas as pd

import figures
from common import models_dir, results_dir

SEEDS, FRACTIONS, REF = (42, 123, 2026), ("B25", "B50", "B"), "MoulSot-v0.3"


def main():
    w = json.loads((results_dir("v7h") / "article_numbers.json").read_text())["wer"]["v7h/test_guard"]
    runs = pd.DataFrame([dict(fraction=f, wer=w[f"{f}_seed{s}"]["b2b"]["WER"],
                              hours=json.loads((models_dir("v7h") / f"{f}_seed{s}" / "run_info.json").read_text())["train_hours_audio"])
                         for f in FRACTIONS for s in SEEDS])
    t = runs.groupby("fraction", sort=False).agg(hours=("hours", "first"), mean=("wer", "mean"), sd=("wer", "std"))
    m = w[REF]["b2b"]
    fig, ax = figures.plt.subplots(figsize=(4.2, 3.0))
    ax.axhspan(m["lo"], m["hi"], color=figures.GREY, alpha=0.15, lw=0)
    ax.axhline(m["WER"], color=figures.GREY, lw=1, ls="--")
    ax.text(t.hours.iloc[-1], m["WER"] + 0.6, REF, ha="right", color=figures.INK2, fontsize=8)
    ax.scatter(runs.hours, runs.wer, color=figures.ORANGE, s=12, alpha=0.45, lw=0, zorder=3)
    ax.errorbar(t.hours, t["mean"], yerr=t.sd, color=figures.ORANGE, marker="o", ms=4, lw=1.5, capsize=3, zorder=4)
    ax.set_xlabel("Business training speech (h)"); ax.set_ylabel("Business test WER (%)")
    ax.set_xticks(t.hours, [f"{h:.1f}" for h in t.hours])
    out = results_dir("v7h") / "analysis"; out.mkdir(parents=True, exist_ok=True)
    figures.save(fig, out / "fig_data_size_3seeds.png")
    print(t.round(2).to_string()); print("written", out / "fig_data_size_3seeds.png")


if __name__ == "__main__":
    main()
