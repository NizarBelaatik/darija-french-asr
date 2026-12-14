"""Step 12: Fig. 4 of the article with seed means. CPU only, saved predictions.

Test WER (repetition guard applied to all systems) on business and general speech. Runs trained with three seeds
(B, E, Q) are shown as the mean of the three seeds; their 95% interval is a clip bootstrap of that mean (the same
resampled clips for the three seeds). Single systems: clip bootstrap of their WER.

    python 12_fig_systems_means.py   -> results/v7h/analysis/fig_wer_by_system_means.png (+ .json)
"""
import importlib.util, json, zlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C
from common import results_dir, PIPELINE

spec = importlib.util.spec_from_file_location("an", PIPELINE / "05_analyze.py")
an = importlib.util.module_from_spec(spec); spec.loader.exec_module(an)
B = C.BOOTSTRAP_RESAMPLES
SEEDS = (42, 123, 2026)
OURS = {"B (business only, 5.9 h)": "B", "E (general + business, 13.6 h)": "E", "Q (Qwen3-ASR, 13.6 h)": "Q",
        "A (general only, 7.7 h)": "A"}
PUBLIC = ["MoulSot-v0.3", "anaszil-whisper-turbo-darija", "boumehdi-wav2vec2-large-xlsr", "TaloCreations-whisper-darija",
          "ychafiqui-whisper-medium-darija", "ychafiqui-whisper-small-darija", "whisper-large-v3",
          "whisper-large-v3-turbo", "Qwen3-ASR-1.7B"]


def main():
    import argparse; ap = argparse.ArgumentParser(); ap.add_argument("--corpus", default="v7h"); ap.parse_args()
    data = an.load(results_dir("v7h") / "test_guard" / "predictions", None)
    out = {}
    for dom in ("b2b", "general"):
        ref = data["MoulSot-v0.3"]; m = (ref.domain == dom).values; n = ref.wn.values[m]
        I = np.random.default_rng(zlib.crc32(f"fig4|{dom}".encode())).integers(0, m.sum(), (B, m.sum()))
        res = {}
        for label, run in OURS.items():
            names = [f"{run}_seed{s}" for s in SEEDS if f"{run}_seed{s}" in data]
            es = [data[k].we.values[m] for k in names]
            point = np.mean([100 * e.sum() / n.sum() for e in es])
            boot = np.mean([100 * e[I].sum(1) / n[I].sum(1) for e in es], axis=0)
            res[label] = dict(WER=point, lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5), seeds=len(names), ours=True)
        for s in PUBLIC:
            e = data[s].we.values[m]
            boot = 100 * e[I].sum(1) / n[I].sum(1)
            res[s] = dict(WER=100 * e.sum() / n.sum(), lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5), seeds=1, ours=False)
        out[dom] = res
    order = sorted(out["b2b"], key=lambda k: out["b2b"][k]["WER"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True)
    for ax, dom, title in zip(axes, ("b2b", "general"), ("Business speech (328 clips, 3 speakers)", "General Darija (1,319 clips)")):
        y = np.arange(len(order))[::-1]
        for yi, k in zip(y, order):
            r = out[dom][k]
            col = "#1F6F6A" if r["ours"] else ("#B2472F" if k == "MoulSot-v0.3" else "#8A867E")
            ax.barh(yi, r["WER"], color=col, height=0.65)
            ax.errorbar(r["WER"], yi, xerr=[[r["WER"] - r["lo"]], [r["hi"] - r["WER"]]], fmt="none", ecolor="#1B2A3A",
                        elinewidth=1, capsize=2.5)
            ax.text(r["hi"] + 1, yi, f"{r['WER']:.1f}", va="center", fontsize=8, color="#1B2A3A")
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, 100); ax.set_xlabel("WER (%), repetition guard applied")
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="x", color="#E3E3E3", lw=0.6); ax.set_axisbelow(True)
    axes[0].set_yticks(np.arange(len(order))[::-1])
    axes[0].set_yticklabels([k + (" — mean of 3 seeds" if out["b2b"][k]["seeds"] == 3 else "") for k in order], fontsize=8)
    fig.tight_layout()
    dst = results_dir("v7h") / "analysis" / "fig_wer_by_system_means.png"
    dst.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dst, dpi=300); print("written", dst)
    (dst.with_suffix(".json")).write_text(json.dumps({d: {k: {a: (round(float(b), 2) if isinstance(b, (float, np.floating)) else b)
                                                              for a, b in v.items()} for k, v in r.items()} for d, r in out.items()}, indent=1))


if __name__ == "__main__":
    main()
