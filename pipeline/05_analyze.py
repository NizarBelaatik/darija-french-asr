"""Step 5: all the article's tables from the saved predictions. No GPU."""
import argparse, datetime, json, platform, re, shutil, subprocess, unicodedata
from pathlib import Path
import sys
import jiwer, numpy as np, pandas as pd
import config as C
from common import clean, corpus_dir, die, fold, load_split, models_dir, results_dir, PIPELINE

AR = re.compile(r"[؀-ۿ]"); LAT = re.compile(r"[a-zà-ÿ]")
HON = re.compile(r"^(سي|السيد|السي|لالة|لاله|madame|monsieur|mme)$")
MAP = dict(zip("بتثجحخدذرزسشصضطظغفقكلمنه", "b t t j  k d d r z s x s d t d r f k k l m n ".split(" ")))


def edits(ref, hyp, chars=False):
    if not hyp.strip():
        n = len(ref) if chars else len(ref.split()); return n, n
    o = (jiwer.process_characters if chars else jiwer.process_words)(ref, hyp)
    return o.substitutions + o.deletions + o.insertions, o.substitutions + o.deletions + o.hits


def load(pred_dir, ref=None):
    """ref: {clip id: reference text} from another corpus (v7 predictions scored against v7h references)."""
    data = {}
    for f in sorted(x for x in Path(pred_dir).glob("*.csv") if not x.name.endswith(".partial.csv")):
        d = pd.read_csv(f, keep_default_na=False).sort_values("id").reset_index(drop=True)
        if ref is not None:
            if not d.id.isin(ref).all():
                die(f"{f.name}: {int((~d.id.isin(ref)).sum())} clips are not in the reference corpus")
            d["reference"] = d.id.map(ref)
        d[["we", "wn"]] = [edits(r, h) for r, h in zip(d.reference, d.prediction)]
        d[["ce", "cn"]] = [edits(r, h, True) for r, h in zip(d.reference, d.prediction)]
        data[f.stem] = d
    if not data:
        die("no predictions found")
    ids = next(iter(data.values())).id.tolist()
    for k, d in data.items():
        if d.id.tolist() != ids:
            die(f"{k} was not scored on the same clips as the other systems")
    return data


def wer(d): return 100 * d.we.sum() / max(d.wn.sum(), 1)


def overall_tables(data, rng):
    rows = []
    # "speaker": one row per B2B test group (speakers never seen in training), for the per-speaker table
    scopes = lambda d: [("all", "all", np.ones(len(d), bool))] + [(c, v, (d[c] == v).values) for c in ("domain", "source", "channel") for v in sorted(d[c].unique())] \
        + [("speaker", v, ((d.domain == "b2b") & (d.group == v)).values) for v in sorted(d[d.domain == "b2b"].group.unique())]
    for k, d in data.items():
        for c, v, m in scopes(d):
            e, n = d.we.values[m], d.wn.values[m]
            I = rng.integers(0, len(e), (C.BOOTSTRAP_RESAMPLES, len(e)))
            b = 100 * e[I].sum(1) / n[I].sum(1)
            rows.append(dict(system=k, scope=c, value=v, clips=int(m.sum()), words=int(n.sum()), WER=100 * e.sum() / n.sum(),
                             lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5), CER=100 * d.ce[m].sum() / d.cn[m].sum(),
                             RTF=d.infer_sec[m].sum() / d.duration[m].sum()))
    return pd.DataFrame(rows)


def seed_table(tab):
    t = tab[tab.system.str.contains(r"_seed\d+$")].copy()
    t["run"] = t.system.str.replace(r"_seed\d+$", "", regex=True)
    return t.groupby(["run", "scope", "value"]).WER.agg(["mean", "std", "count"]).reset_index()


def paired(data, rng):
    def pick(name):
        c = sorted(k for k in data if k.startswith(name + "_seed")) if name in C.RUNS else [name] if name in data else []
        return data[c[0]] if c else None
    rows = []
    first = next(iter(data.values()))
    for label, mask in [("all", np.ones(len(first), bool))] + [(f"domain={v}", (first.domain == v).values) for v in sorted(first.domain.unique())]:
        block = []
        for a, b in C.COMPARISONS:
            x, y = pick(a), pick(b)
            if x is None or y is None:
                continue
            xe, ye, n = x.we.values[mask], y.we.values[mask], x.wn.values[mask]
            I = rng.integers(0, len(xe), (C.BOOTSTRAP_RESAMPLES, len(xe)))
            d = 100 * (xe[I].sum(1) / n[I].sum(1) - ye[I].sum(1) / n[I].sum(1))
            u, inv = np.unique(first.group.values[mask], return_inverse=True)
            X, Y, N = [np.bincount(inv, weights=v, minlength=len(u)) for v in (xe, ye, n)]
            J = rng.integers(0, len(u), (C.BOOTSTRAP_RESAMPLES, len(u)))
            dc = 100 * (X[J].sum(1) / N[J].sum(1) - Y[J].sum(1) / N[J].sum(1))
            pv = lambda s: max(min(1.0, 2 * min((s <= 0).mean(), (s >= 0).mean())), 2 / C.BOOTSTRAP_RESAMPLES)
            block.append(dict(subset=label, a=a, b=b, diff=100 * (xe.sum() / n.sum() - ye.sum() / n.sum()), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), p=pv(d),
                              group_lo=np.percentile(dc, 2.5), group_hi=np.percentile(dc, 97.5), group_p=pv(dc), n_groups=len(u)))
        if block:
            df = pd.DataFrame(block)
            for c in ("p", "group_p"):
                o = df[c].sort_values(); df.loc[o.index, c + "_holm"] = (o * np.arange(len(o), 0, -1)).cummax().clip(upper=1)
            rows.append(df)
    return pd.concat(rows) if rows else pd.DataFrame()


def strata(d):
    d = d.copy(); d["uw"] = d.we / d.wn.replace(0, np.nan)
    d["cs"] = d.reference.map(lambda r: bool(AR.search(r) and LAT.search(r))); d["no_lat"] = d.reference.map(lambda r: not LAT.search(r))
    rows = []
    for lo, hi, lab in ((1, 2, "1-2"), (3, 4, "3-4"), (5, 8, "5-8"), (9, 10**6, ">8")):
        q = d[(d.wn >= lo) & (d.wn <= hi)]
        rows.append(dict(table="length", group=lab, restrict="", n=len(q), words_mean=q.wn.mean(), mean_utt_WER=100 * q.uw.mean(), corpus_WER=wer(q)))
    for rs, c in (("all lengths", np.ones(len(d), bool)), (">4 words", (d.wn > 4).values)):
        for g, m in (("darija-only", d.no_lat.values), ("code-switched", d.cs.values)):
            q = d[c & m]; rows.append(dict(table="code_switch", group=g, restrict=rs, n=len(q), words_mean=q.wn.mean(), mean_utt_WER=100 * q.uw.mean(), corpus_WER=wer(q)))
    return pd.DataFrame(rows)


def script(w): return "lat" if LAT.search(w) and not AR.search(w) else ("ar" if AR.search(w) else "num")


def skel(w):
    if AR.search(w):
        s = "".join(MAP.get(c, "") for c in w)
    else:
        s = "".join(c for c in unicodedata.normalize("NFD", w) if unicodedata.category(c) != "Mn")
        for a, b in (("ch", "x"), ("ph", "f"), ("qu", "k"), ("gn", "n"), ("c(?=[ei])", "s"), ("c", "k"), ("q", "k"), ("v", "f"), ("p", "b"), ("[aeiouyhw']", "")):
            s = re.sub(a, b, s)
    return re.sub(r"(.)\1+", r"\1", s)


def lev(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        c = [i]
        for j, y in enumerate(b, 1):
            c.append(min(p[j] + 1, c[-1] + 1, p[j - 1] + (x != y)))
        p = c
    return p[-1]


def decompose(d):
    """Same rule-based definitions as article section 7.3. ok: 0 wrong, 1 right, 2 candidate variant."""
    v = dict(S=0, D=0, I=0, N=0, X=0, P=0); tokens = []
    for r, h in zip(d.reference, d.prediction):
        r, h = fold(r), fold(h); rw, hw = r.split(), h.split()
        if not rw:
            continue
        if not hw:
            v["D"] += len(rw); v["N"] += len(rw); tokens += [(rw, i, 0) for i in range(len(rw))]; continue
        o = jiwer.process_words(r, h)
        v["N"] += o.hits + o.substitutions + o.deletions; v["S"] += o.substitutions; v["D"] += o.deletions; v["I"] += o.insertions
        ok = [0] * len(rw)
        for c in o.alignments[0]:
            if c.type == "equal":
                ok[c.ref_start_idx:c.ref_end_idx] = [1] * (c.ref_end_idx - c.ref_start_idx)
            elif c.type == "substitute":
                for i, j in zip(range(c.ref_start_idx, c.ref_end_idx), range(c.hyp_start_idx, c.hyp_end_idx)):
                    a, b = rw[i], hw[j]; sa, sb = skel(a), skel(b)
                    if {script(a), script(b)} == {"ar", "lat"}:
                        if len(sa) >= 2 and sa == sb: v["X"] += 1; ok[i] = 2
                    elif script(a) == script(b) != "num" and len(a) >= 4 and (lev(a, b) <= 1 or (len(sa) >= 3 and sa == sb and lev(a, b) <= 2)):
                        v["P"] += 1; ok[i] = 2
        tokens += [(rw, i, ok[i]) for i in range(len(rw))]
    return v, tokens


def script_aware(d):
    """Script-aware scores under our convention (Darija in Arabic script, French in Latin script).

    Every reference word gets exactly one outcome, so nothing is counted twice:
      correct       same word, same script
      wrong_script  same word (same consonant skeleton) in the other script: a convention error, not a
                    recognition error (French written in Arabic letters, or Darija written in Latin letters)
      lexical       a different word, or the word is missing; insertions are lexical errors too
    LER  = (lexical + insertions) / N           recognition errors, whatever the script
    SER  = wrong_script / (correct + wrong_script)   script errors among the words that were recognised
    WER  = LER + wrong_script / N                 (the usual folded WER)
    Scores per reference script too: french (Latin words in the reference) and darija (Arabic words)."""
    c = {k: dict(N=0, ok=0, xs=0) for k in ("all", "french", "darija")}; ins = 0
    for r, h in zip(d.reference, d.prediction):
        rw, hw = fold(r).split(), fold(h).split()
        if not rw:
            ins += len(hw); continue
        st = [0] * len(rw)                                    # 0 lexical, 1 correct, 2 wrong script
        if hw:
            o = jiwer.process_words(" ".join(rw), " ".join(hw)); ins += o.insertions
            for a in o.alignments[0]:
                if a.type == "equal":
                    st[a.ref_start_idx:a.ref_end_idx] = [1] * (a.ref_end_idx - a.ref_start_idx)
                elif a.type == "substitute":
                    for i, j in zip(range(a.ref_start_idx, a.ref_end_idx), range(a.hyp_start_idx, a.hyp_end_idx)):
                        x, y = rw[i], hw[j]
                        if {script(x), script(y)} == {"ar", "lat"} and len(skel(x)) >= 2 and skel(x) == skel(y):
                            st[i] = 2
        for w, s in zip(rw, st):
            for k in ("all", {"lat": "french", "ar": "darija"}.get(script(w))):
                if k:
                    c[k]["N"] += 1; c[k]["ok"] += s == 1; c[k]["xs"] += s == 2
    row = {}
    for k, v in c.items():
        N = max(v["N"], 1); lex = v["N"] - v["ok"] - v["xs"] + (ins if k == "all" else 0)
        row.update({f"{k}_words": v["N"], f"{k}_LER": 100 * lex / N,
                    f"{k}_SER": 100 * v["xs"] / max(v["ok"] + v["xs"], 1), f"{k}_WER": 100 * (lex + v["xs"]) / N})
    return row


def harmonisation_table(old_corpus, new_corpus, part, rng):
    """v7 models (old corpus) vs v7h models (new corpus), same run and seed, both scored against the NEW
    references. gain > 0: the harmonised model makes fewer errors. p: paired bootstrap over clips;
    p_group: over whole groups (speakers)."""
    sp = load_split(new_corpus, [part.split("_")[0]]); ref = dict(zip(sp.id, sp.text.map(clean)))   # "test_guard" -> test
    old = load(results_dir(old_corpus) / part / "predictions", ref)
    new = load(results_dir(new_corpus) / part / "predictions")
    rows = []
    for name in sorted(set(old) & set(new)):
        x, y = old[name], new[name]
        if x.id.tolist() != y.id.tolist():
            die(f"{name}: v7 and v7h predictions are not on the same clips")
        for dom in ["all"] + sorted(x.domain.unique()):
            m = np.ones(len(x), bool) if dom == "all" else (x.domain == dom).values
            xe, ye, n = x.we.values[m], y.we.values[m], x.wn.values[m]
            I = rng.integers(0, m.sum(), (C.BOOTSTRAP_RESAMPLES, m.sum()))
            d = 100 * (xe[I].sum(1) - ye[I].sum(1)) / n[I].sum(1)
            u, inv = np.unique(x.group.values[m], return_inverse=True)
            X, Y, N = [np.bincount(inv, weights=v, minlength=len(u)) for v in (xe, ye, n)]
            J = rng.integers(0, len(u), (C.BOOTSTRAP_RESAMPLES, len(u)))
            dg = 100 * (X[J].sum(1) - Y[J].sum(1)) / N[J].sum(1)
            pv = lambda s: max(min(1.0, 2 * min((s <= 0).mean(), (s >= 0).mean())), 2 / C.BOOTSTRAP_RESAMPLES)
            a, b = script_aware(x[m]), script_aware(y[m])
            rows.append(dict(system=name, domain=dom, clips=int(m.sum()), WER_old=wer(x[m]), WER_new=wer(y[m]),
                             gain=100 * (xe.sum() - ye.sum()) / n.sum(), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5),
                             p=pv(d), p_group=pv(dg), n_groups=len(u),
                             LER_old=a["all_LER"], LER_new=b["all_LER"], SER_old=a["all_SER"], SER_new=b["all_SER"],
                             french_SER_old=a["french_SER"], french_SER_new=b["french_SER"]))
    t = pd.DataFrame(rows)
    if len(t):                                              # seeds pooled: mean gain per run
        t["run"] = t.system.str.replace(r"_seed\d+$", "", regex=True)
    return t


def token_rows(sysname, tokens):
    def boundary(rw, i):
        s = script(rw[i])
        return s != "num" and ((i > 0 and script(rw[i - 1]) not in (s, "num")) or (i + 1 < len(rw) and script(rw[i + 1]) not in (s, "num")))
    cats = {"all": lambda t: True, "darija_arabic": lambda t: script(t[0][t[1]]) == "ar", "french_latin": lambda t: script(t[0][t[1]]) == "lat",
            "french_commercial": lambda t: t[0][t[1]] in C.COMMERCIAL_TERMS, "digits": lambda t: script(t[0][t[1]]) == "num",
            "switch_adjacent": lambda t: boundary(t[0], t[1]), "not_switch_adjacent": lambda t: script(t[0][t[1]]) != "num" and not boundary(t[0], t[1]),
            "name_after_honorific": lambda t: t[1] > 0 and HON.match(t[0][t[1] - 1]) is not None}
    rows = []
    for c, f in cats.items():
        q = [t for t in tokens if f(t)]; n = len(q); e = sum(t[2] == 0 for t in q); v = sum(t[2] == 2 for t in q)
        rows.append(dict(system=sysname, category=c, n=n, strict_err=100 * (e + v) / max(n, 1), tolerant_err=100 * e / max(n, 1)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="test", help="results folder to analyze")
    ap.add_argument("--corpus", default=C.CORPUS_NAME)
    ap.add_argument("--compare-old", help="also write table_<old>_vs_<corpus>.csv: models of an older corpus (v7) vs "
                                          "this corpus' models, same run and seed, on this corpus' references")
    ap.add_argument("--ref-corpus", help="score against this corpus' references (same clips), e.g. v7 predictions "
                                         "against v7h: results go to <part>/ref_<corpus>")
    a = ap.parse_args()
    out = results_dir(a.corpus) / a.part
    ref = None
    if a.ref_corpus:
        sp = load_split(a.ref_corpus, ["train", "val", "test"])
        ref = dict(zip(sp.id, sp.text.map(clean)))
        pred_dir, out = out / "predictions", out / f"ref_{a.ref_corpus}"
        out.mkdir(exist_ok=True)
    else:
        pred_dir = out / "predictions"
    data = load(pred_dir, ref)
    rng = np.random.default_rng(42)
    tab = overall_tables(data, rng); tab.round(3).to_csv(out / "table_wer.csv", index=False)
    seed_table(tab).round(3).to_csv(out / "table_seed_stability.csv", index=False)
    paired(data, rng).round(4).to_csv(out / "table_paired.csv", index=False)
    O, K, L, S, SA = [], [], [], [], []
    for k, d in data.items():
        for dom in ["all"] + sorted(d.domain.unique()):
            SA.append(dict(system=k, domain=dom, **script_aware(d if dom == "all" else d[d.domain == dom])))
        v, toks = decompose(d); N = max(v["N"], 1); fw = 100 * (v["S"] + v["D"] + v["I"]) / N
        nl = d[~d.reference.map(lambda r: bool(LAT.search(r)))]
        O.append(dict(system=k, raw=wer(d), folded=fw, spelling_var=100 * v["P"] / N, cross_script_var=100 * v["X"] / N, tolerant=fw - 100 * (v["P"] + v["X"]) / N,
                      sub=100 * v["S"] / N, dele=100 * v["D"] / N, ins=100 * v["I"] / N, no_latin_clips=len(nl), no_latin_WER=wer(nl)))
        K += token_rows(k, toks)
        S.append(strata(d).assign(system=k))
        t = 1000 * d.infer_sec
        L.append(dict(system=k, RTF=d.infer_sec.sum() / d.duration.sum(), ms_mean=t.mean(), ms_p50=t.quantile(.5), ms_p95=t.quantile(.95), ms_p99=t.quantile(.99), ms_max=t.max(), pct_over_500ms=100 * (t > 500).mean()))
    pd.DataFrame(O).round(2).to_csv(out / "table_orthography.csv", index=False)
    pd.DataFrame(SA).round(2).to_csv(out / "table_script_aware.csv", index=False)
    pd.DataFrame(K).round(2).to_csv(out / "table_word_types.csv", index=False)
    pd.concat(S).round(2).to_csv(out / "table_length_codeswitch.csv", index=False)
    pd.DataFrame(L).round(3).to_csv(out / "table_latency.csv", index=False)
    article_outputs(a.corpus, a.part, out, data, tab)
    if a.compare_old:
        h = harmonisation_table(a.compare_old, a.corpus, a.part, rng)
        h.round(4).to_csv(out / f"table_{a.compare_old}_vs_{a.corpus}.csv", index=False)
        if len(h):
            print(f"\n{a.compare_old} vs {a.corpus} (gain > 0 = fewer errors after harmonisation)")
            print(h[["system", "domain", "WER_old", "WER_new", "gain", "lo", "hi", "p", "SER_old", "SER_new"]].round(3).to_string(index=False))
    print(tab[tab.scope.isin(["all", "domain"])].sort_values(["scope", "value", "WER"]).round(2).to_string(index=False))
    print("\nTables, figures and snapshot in", out)


def display_names(systems):
    names = {}
    for s in systems:
        run, _, seed = s.partition("_seed")
        names[s] = f"{run}: {C.RUNS[run]['label']}" + (f" (seed {seed})" if seed != str(C.SEEDS[0]) else "") if run in C.RUNS else s
    return names


def article_outputs(corpus, part, out, data, tab):
    """Figures for the article, plus a snapshot of everything needed to reproduce the numbers."""
    import figures
    fig_dir = out / "figures"; fig_dir.mkdir(exist_ok=True)
    names = display_names(data)
    main = [s for s in data if "_seed" not in s or s.endswith(f"_seed{C.SEEDS[0]}")]     # one seed per run in plots
    t = tab[tab.system.isin(main)]
    pick = {s.split("_seed")[0]: s for s in main if "_seed" in s}
    seeds = pd.read_csv(out / "table_seed_stability.csv")
    strata = pd.read_csv(out / "table_length_codeswitch.csv")
    best = ("E" if "E" in pick else next(iter(pick), None))
    for fn, args in ((figures.wer_by_system, (t, names, fig_dir / "fig_wer_by_system.png")),
                     (figures.accuracy_latency, (t, names, fig_dir / "fig_accuracy_latency.png")),
                     (figures.data_composition, (t, pick, fig_dir / "fig_data_composition.png")),
                     (figures.rank_effect, (t, seeds, fig_dir / "fig_rank_effect.png")),
                     (figures.length_codeswitch, (strata, pick.get(best), fig_dir / "fig_length_codeswitch.png"))):
        try:
            fn(*args)
        except Exception as e:
            print(f"figure {fn.__name__} not made: {e}")
    snap = out / "snapshot"; snap.mkdir(exist_ok=True)
    shutil.copy(PIPELINE / "config.py", snap / "config.py")
    for f in ("build_report.json", "split_report.json", "split.lock.json", "test_access_log.jsonl"):
        if (corpus_dir(corpus) / f).exists():
            shutil.copy(corpus_dir(corpus) / f, snap / f)
    runs = {d.name: json.loads((d / "run_info.json").read_text()) for d in models_dir(corpus).glob("*_seed*") if (d / "run_info.json").exists()}
    (snap / "runs.json").write_text(json.dumps(runs, indent=2, ensure_ascii=False))
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (snap / "pip_freeze.txt").write_text(freeze)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout
    (snap / "environment.json").write_text(json.dumps(dict(created=datetime.datetime.now().isoformat(timespec="seconds"), python=platform.python_version(), gpu=gpu.strip(), part=part), indent=2))
    # A short readable summary for writing the article
    lines = [f"# Results: {part} ({corpus})", "", "## WER by domain (95% CI)", ""]
    for d in sorted(t[t.scope == "domain"].value.unique()):
        q = t[(t.scope == "domain") & (t.value == d)].sort_values("WER")
        lines += [f"### {d}", "", "| System | WER | 95% CI | CER | RTF | clips |", "|---|---|---|---|---|---|"]
        lines += [f"| {names.get(r.system, r.system)} | {r.WER:.2f} | {r.lo:.2f}–{r.hi:.2f} | {r.CER:.2f} | {r.RTF:.3f} | {r.clips} |" for r in q.itertuples()]
        lines.append("")
    if not seeds.empty:
        q = seeds[seeds.scope == "domain"]
        lines += ["## Stability across seeds (mean ± sd of WER)", "", "| Run | Domain | Mean | SD | Seeds |", "|---|---|---|---|---|"]
        lines += [f"| {r.run} | {r.value} | {r['mean']:.2f} | {0 if pd.isna(r['std']) else r['std']:.2f} | {r['count']} |" for _, r in q.iterrows()]
    (out / "SUMMARY.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
