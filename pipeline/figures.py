"""Article figures (PNG 300 dpi + PDF). Colors follow one fixed order: adapted combined models blue,
single-source runs orange, the Qwen3-ASR run (Q) green, public / unadapted systems grey."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#898781"
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})


def save(fig, path):
    fig.savefig(path); fig.savefig(str(path).rsplit(".", 1)[0] + ".pdf"); plt.close(fig)


def kind_color(name):
    run = name.split("_seed")[0]
    if run in ("C", "D", "E"): return BLUE
    if run in ("A", "B"): return ORANGE
    if run == "Q": return AQUA          # same data as E, Qwen3-ASR base model
    return GREY


def learning_curves(p, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6))
    if p["losses"]:
        s, l = zip(*p["losses"]); a.plot(s, l, color=BLUE, lw=1.5)
    a.set_title("Training loss", loc="left", color=INK, fontsize=9); a.set_xlabel("step")
    ev = pd.DataFrame(p["evals"])
    for col, c in (("wer_b2b", BLUE), ("wer_general", ORANGE)):
        if col in ev:
            b.plot(ev.step, 100 * ev[col], color=c, lw=1.5, marker="o", ms=3, label=col.replace("wer_", ""))
    if p.get("best"):
        b.axvline(p["best"]["step"], color=GREY, lw=0.8, ls="--"); b.text(p["best"]["step"], b.get_ylim()[1], " kept", color=INK2, va="top", fontsize=8)
    b.set_title("Validation WER (%)", loc="left", color=INK, fontsize=9); b.set_xlabel("step"); b.legend(fontsize=8)
    fig.suptitle(f"{p['run']} · {p['label']} · seed {p['seed']}", x=0.01, ha="left", color=INK, fontsize=10)
    save(fig, path)


def wer_by_system(tab, names, path):
    """Dot + 95% CI per system, one panel per domain, sorted by B2B WER."""
    doms = [d for d in ("b2b", "general") if ((tab.scope == "domain") & (tab.value == d)).any()]
    t = tab[tab.scope == "domain"]
    order = t[t.value == doms[0]].sort_values("WER", ascending=False).system.tolist()
    fig, axes = plt.subplots(1, len(doms), figsize=(3.6 * len(doms), 0.32 * len(order) + 0.9), sharey=True)
    for ax, d in zip(np.atleast_1d(axes), doms):
        q = t[t.value == d].set_index("system").reindex(order)
        y = np.arange(len(order))
        for i, (s, r) in enumerate(q.iterrows()):
            ax.plot([r.lo, r.hi], [i, i], color=kind_color(s), lw=1.5, solid_capstyle="round")
            ax.plot(r.WER, i, "o", color=kind_color(s), ms=5, mec="white", mew=1)
        ax.set_yticks(y, [names.get(s, s) for s in order]); ax.set_title({"b2b": "B2B speech", "general": "General Darija"}[d], loc="left", color=INK, fontsize=9)
        ax.set_xlabel("WER (%) with 95% CI"); ax.grid(axis="y", visible=False)
    save(fig, path)


def accuracy_latency(tab, names, path):
    t = tab[(tab.scope == "domain") & (tab.value == "b2b")]
    if t.empty: return
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for _, r in t.iterrows():
        c = kind_color(r.system)
        ax.plot([r.RTF, r.RTF], [r.lo, r.hi], color=c, lw=1.2)
        ax.plot(r.RTF, r.WER, "o", color=c, ms=6, mec="white", mew=1)
        ax.annotate(names.get(r.system, r.system), (r.RTF, r.WER), xytext=(5, 2), textcoords="offset points", fontsize=7, color=INK2)
    ax.set_xscale("log"); ax.set_xlabel("Real-time factor (log scale, batch size 1)"); ax.set_ylabel("B2B WER (%)")
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], marker="o", ls="", color=c) for c in (BLUE, ORANGE, GREY)],
              ["combined-data runs", "single-source runs", "public / unadapted"], fontsize=7, loc="upper right")
    save(fig, path)


def data_composition(tab, pick, path):
    runs = [r for r in ("A", "B", "C") if r in pick]
    if not runs: return
    t = tab[tab.scope == "domain"]
    fig, ax = plt.subplots(figsize=(4.6, 2.8)); w = 0.36
    for k, (d, c) in enumerate((("b2b", BLUE), ("general", ORANGE))):
        q = t[t.value == d].set_index("system")
        xs = [i + (k - 0.5) * w for i in range(len(runs))]
        vals = [q.WER.get(pick[r], np.nan) for r in runs]
        err = [[v - q.lo.get(pick[r], v) for r, v in zip(runs, vals)], [q.hi.get(pick[r], v) - v for r, v in zip(runs, vals)]]
        ax.bar(xs, vals, w - 0.04, color=c, label={"b2b": "B2B speech", "general": "General Darija"}[d], yerr=err,
               error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
    ax.set_xticks(range(len(runs)), [{"A": "General only", "B": "B2B only", "C": "Combined"}[r] for r in runs])
    ax.set_ylabel("WER (%)"); ax.legend(fontsize=8); ax.grid(axis="x", visible=False)
    save(fig, path)


def rank_effect(tab, seeds, path):
    """WER vs trainable parameters for r = 8, 32, 64 (mean over seeds when there are several)."""
    rows = []
    for run, r in (("D", 8), ("C", 32), ("E", 64)):
        for d in ("b2b", "general"):
            q = seeds[(seeds.run == run) & (seeds.scope == "domain") & (seeds.value == d)]
            if not q.empty:
                rows.append(dict(params=r * 0.768, domain=d, mean=q["mean"].iloc[0], sd=q["std"].fillna(0).iloc[0]))
    if not rows: return
    df = pd.DataFrame(rows); fig, ax = plt.subplots(figsize=(4.2, 2.8))
    for d, c in (("b2b", BLUE), ("general", ORANGE)):
        q = df[df.domain == d]
        ax.errorbar(q.params, q["mean"], yerr=q.sd, color=c, lw=2, marker="o", ms=6, mec="white", capsize=2, label={"b2b": "B2B speech", "general": "General Darija"}[d])
    ax.set_xscale("log"); ax.set_xticks([6.144, 24.576, 49.152], ["6.1 M\n(r=8)", "24.6 M\n(r=32)", "49.2 M\n(r=64)"])
    ax.set_xlabel("Trainable LoRA parameters"); ax.set_ylabel("WER (%)"); ax.legend(fontsize=8)
    save(fig, path)


def length_codeswitch(strata, system, path):
    s = strata[strata.system == system]
    if s.empty: return
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7))
    L = s[s.table == "length"]
    a.bar(L.group, L.mean_utt_WER, 0.6, color=BLUE)
    for x, (v, n) in enumerate(zip(L.mean_utt_WER, L.n)):
        a.text(x, v, f"n={n}", ha="center", va="bottom", fontsize=7, color=INK2)
    a.set_xlabel("Reference length (words)"); a.set_ylabel("Mean utterance WER (%)"); a.grid(axis="x", visible=False)
    a.set_title("(a) Utterance length", loc="left", color=INK, fontsize=9)
    Cs = s[s.table == "code_switch"]; w = 0.36
    for k, (g, c) in enumerate((("darija-only", ORANGE), ("code-switched", BLUE))):
        q = Cs[Cs.group == g]
        b.bar([i + (k - 0.5) * w for i in range(len(q))], q.mean_utt_WER, w - 0.04, color=c, label=g)
    b.set_xticks([0, 1], ["all lengths", "> 4 words"]); b.set_ylabel("Mean utterance WER (%)"); b.legend(fontsize=8)
    b.set_title("(b) Code-switching, before and after length control", loc="left", color=INK, fontsize=9); b.grid(axis="x", visible=False)
    save(fig, path)
