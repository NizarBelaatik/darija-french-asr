"""Step 9: every statistic quoted in the article, computed in one place. CPU only, reads saved predictions.

05_analyze.py draws all its bootstrap resamples from one random stream, so adding a system (e.g. Q) shifts the
confidence intervals and p-values of the systems after it in the second decimal. Here every statistic has its own
seed, derived from its name, so a number never changes when other systems are added.

    python 09_article_numbers.py            -> results/v7h/article_numbers.json and .md
"""
import importlib.util, json, zlib
from pathlib import Path

import numpy as np, pandas as pd

import config as C
from common import clean, load_split, results_dir, PIPELINE

spec = importlib.util.spec_from_file_location("an", PIPELINE / "05_analyze.py")
an = importlib.util.module_from_spec(spec); spec.loader.exec_module(an)

B = C.BOOTSTRAP_RESAMPLES
NEW, OLD = "v7h", "v7"
OURS = ["A_seed42", "B_seed42", "E_seed42", "E_seed123", "E_seed2026", "Q_seed42", "Q_seed123", "Q_seed2026"]
REF = "MoulSot-v0.3"


def rng(*key):
    return np.random.default_rng(zlib.crc32("|".join(map(str, key)).encode()))


def pv(s):
    return max(min(1.0, 2 * min((s <= 0).mean(), (s >= 0).mean())), 2 / B)


_cache = {}
def preds(corpus, part, ref_corpus=None):
    k = (corpus, part, ref_corpus)
    if k not in _cache:
        ref = None
        if ref_corpus:
            sp = load_split(ref_corpus, [part.split("_")[0]]); ref = dict(zip(sp.id, sp.text.map(clean)))
        _cache[k] = an.load(results_dir(corpus) / part / "predictions", ref)
    return _cache[k]


def mask(d, dom):
    return np.ones(len(d), bool) if dom == "all" else (d.domain == dom).values


def wer_ci(d, dom, key):
    m = mask(d, dom); e, n = d.we.values[m], d.wn.values[m]
    I = rng("wer", *key).integers(0, len(e), (B, len(e)))
    b = 100 * e[I].sum(1) / n[I].sum(1)
    return dict(WER=round(100 * e.sum() / n.sum(), 2), lo=round(np.percentile(b, 2.5), 2), hi=round(np.percentile(b, 97.5), 2))


def paired(x, y, dom, key):
    m = mask(x, dom); xe, ye, n = x.we.values[m], y.we.values[m], x.wn.values[m]
    I = rng("pair", *key).integers(0, len(xe), (B, len(xe)))
    d = 100 * (xe[I].sum(1) - ye[I].sum(1)) / n[I].sum(1)
    u, inv = np.unique(x.group.values[m], return_inverse=True)
    X, Y, N = [np.bincount(inv, weights=v, minlength=len(u)) for v in (xe, ye, n)]
    J = rng("group", *key).integers(0, len(u), (B, len(u)))
    g = 100 * (X[J].sum(1) - Y[J].sum(1)) / N[J].sum(1)
    return dict(diff=round(100 * (xe.sum() - ye.sum()) / n.sum(), 2), lo=round(np.percentile(d, 2.5), 2),
                hi=round(np.percentile(d, 97.5), 2), p=round(pv(d), 4), p_group=round(pv(g), 4), groups=len(u))


def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return [round(float(a), 4) for a in adj]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=NEW, help="accepted for runner.step; the article always uses v7h (and v7)")
    ap.parse_args()
    out = dict(wer={}, paired={}, harmonisation={}, holm={})
    # ---- WER with CI: every system, every part used in the article
    for corpus, part in ((NEW, "test"), (NEW, "test_guard"), (NEW, "val_guard"), (OLD, "test_guard"), (OLD, "val_guard")):
        data = preds(corpus, part)
        out["wer"][f"{corpus}/{part}"] = {s: {dom: wer_ci(d, dom, (corpus, s, dom)) for dom in ("all", "b2b", "general")}
                                          for s, d in data.items()}
    # ---- paired comparisons
    def add(name, corpus, part, a, b, dom):
        data = preds(corpus, part)
        if a in data and b in data:
            out["paired"][f"{name}|{corpus}/{part}|{dom}"] = dict(a=a, b=b, **paired(data[a], data[b], dom, (name, dom)))   # same seed raw/guarded
    for part in ("test", "test_guard"):
        for dom in ("b2b", "general", "all"):
            for s in OURS:
                add(f"{s} vs {REF}", NEW, part, s, REF, dom)
            for seed in (42, 123, 2026):
                add(f"E_seed{seed} vs B_seed42", NEW, part, f"E_seed{seed}", "B_seed42", dom)
                add(f"Q_seed{seed} vs E_seed{seed}", NEW, part, f"Q_seed{seed}", f"E_seed{seed}", dom)
                add(f"E_seed{seed} vs A_seed42", NEW, part, f"E_seed{seed}", "A_seed42", dom)
            add("Q_seed42 vs Qwen3-ASR-1.7B", NEW, part, "Q_seed42", "Qwen3-ASR-1.7B", dom)
            for seed in (42, 123, 2026):                              # data size: fractions of the business data
                for f in (f"B25_seed{seed}", f"B50_seed{seed}"):
                    add(f"{f} vs B_seed{seed}", NEW, part, f, f"B_seed{seed}", dom)   # same seed (skipped if B missing)
                    if seed != 42:
                        add(f"{f} vs B_seed42", NEW, part, f, "B_seed42", dom)
                    add(f"{f} vs {REF}", NEW, part, f, REF, dom)
                if seed != 42:                                        # extra B seeds: outside the Holm family of Table 7
                    add(f"B_seed{seed} vs {REF}", NEW, part, f"B_seed{seed}", REF, dom)
    for dom in ("b2b", "general", "all"):
        for seed in (42, 123, 2026):
            add(f"E_seed{seed} vs C_seed42 (v7)", OLD, "test_guard", f"E_seed{seed}", "C_seed42", dom)
    # ---- Holm within each column of Table 7 (our 7 adapted runs vs MoulSot-v0.3)
    for part in ("test", "test_guard"):
        for dom in ("b2b", "general"):
            keys = [f"{s} vs {REF}|{NEW}/{part}|{dom}" for s in OURS if s != "A_seed42"]
            keys = [k for k in keys if k in out["paired"]]
            out["holm"][f"{part}|{dom}"] = dict(zip([k.split(" vs")[0] for k in keys], holm([out["paired"][k]["p"] for k in keys])))
    # ---- harmonisation: v7 model vs v7h model, same run and seed, both on v7h references
    for part in ("val_guard", "test_guard"):
        old = preds(OLD, part, NEW); new = preds(NEW, part)
        for s in sorted(set(old) & set(new)):
            x, y = old[s], new[s]
            assert x.id.tolist() == y.id.tolist()
            for dom in ("b2b", "general", "all"):
                m = mask(x, dom)
                a, b = an.script_aware(x[m]), an.script_aware(y[m])
                out["harmonisation"][f"{s}|{part}|{dom}"] = dict(
                    **paired(x, y, dom, ("harm", s, part, dom)),
                    WER_v7=round(an.wer(x[m]), 2), WER_v7h=round(an.wer(y[m]), 2),
                    LER_v7=round(a["all_LER"], 2), LER_v7h=round(b["all_LER"], 2),
                    french_SER_v7=round(a["french_SER"], 2), french_SER_v7h=round(b["french_SER"], 2))
    dst = results_dir(NEW) / "article_numbers.json"
    dst.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    # readable summary
    md = ["# Article numbers (one seed per statistic)", ""]
    for k, v in out["paired"].items():
        md.append(f"- {k}: {v['diff']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}] p={v['p']} p_group={v['p_group']}")
    md += ["", "## Holm (Table 7 columns)"] + [f"- {k}: {v}" for k, v in out["holm"].items()]
    md += ["", "## Harmonisation"] + [f"- {k}: {v}" for k, v in out["harmonisation"].items()]
    (results_dir(NEW) / "article_numbers.md").write_text("\n".join(md))
    print("written", dst)


if __name__ == "__main__":
    main()
