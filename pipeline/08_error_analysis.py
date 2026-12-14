"""Step 8: analyses behind the article's error-analysis section. CPU only, reads saved predictions and logs.

    python 08_error_analysis.py                 (all analyses, test predictions already scored by 04/07)
    python 08_error_analysis.py --only oov loops

Analyses (article section in brackets):
  consistency  [7.3] orthographic consistency of the training targets in v7 vs v7h, and how the Whisper and
                     Qwen tokenizers split French words written in Arabic vs Latin script; training-loss curves.
  oov          [7.4] business test words absent from the general, business or combined training transcripts,
                     and the word error rate of every system on each class.
  loops        [7.5] clips where the repetition guard changed the output: acoustic and textual characteristics
                     compared with all other clips.
  profiles     [7.6] substitution / deletion / insertion rates per system (encoder-decoder vs LLM-based decoders).
  rank         [6.5] adapter rank (v7 runs D r=8, C r=32, E r=64): trainable parameters, step of the best
                     checkpoint, validation and test WER, training loss, curves.
  examples     [7.7] candidate examples from the public DODa test clips only (business clips never appear).

Everything is written to results/<corpus>/analysis/. Business text appears only in files whose name starts with
PRIVATE_ (for the authors; never put them in the article or a public repository).
"""
import argparse, difflib, json, re
from collections import Counter, defaultdict
from pathlib import Path

import jiwer, numpy as np, pandas as pd, soundfile as sf
from scipy.stats import mannwhitneyu

import figures as F
from common import clean, corpus_dir, fold, load_split, models_dir, resolve, results_dir

AR = re.compile(r"[؀-ۿ]"); LAT = re.compile(r"[a-zà-ÿ]")
SOURCE_LABEL = {"calls": "telephone calls", "elicited": "prompted recordings", "recordings": "recording session"}
MAIN = ["A_seed42", "B_seed42", "E_seed42", "E_seed123", "E_seed2026", "MoulSot-v0.3", "Qwen3-ASR-1.7B", "whisper-large-v3-turbo"]


def is_lat(w): return bool(LAT.search(w)) and not AR.search(w)
def is_ar(w): return bool(AR.search(w))
def words(t): return fold(clean(t)).split()


def systems_in(pred_dir):
    have = {f.stem for f in Path(pred_dir).glob("*.csv") if not f.name.endswith(".partial.csv")}
    q = sorted(s for s in have if s.startswith("Q_seed"))
    return [s for s in MAIN if s in have] + q


def read_pred(pred_dir, name):
    return pd.read_csv(Path(pred_dir) / f"{name}.csv", keep_default_na=False).set_index("id")


def ref_word_correct(ref, hyp):
    """For each reference word (after fold): 1 if aligned to an identical hypothesis word."""
    rw = fold(ref).split()
    if not rw:
        return rw, []
    if not fold(hyp).strip():
        return rw, [0] * len(rw)
    ok = [0] * len(rw)
    for c in jiwer.process_words(fold(ref), fold(hyp)).alignments[0]:
        if c.type == "equal":
            ok[c.ref_start_idx:c.ref_end_idx] = [1] * (c.ref_end_idx - c.ref_start_idx)
    return rw, ok


def md_table(df, floatfmt=2):
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].round(floatfmt)
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join(lines)


# ---------------------------------------------------------------- 7.3 consistency
def harmonised_pairs(corpus):
    """(original Arabic-script form, harmonised Latin form) word pairs from the clips changed by harmonisation."""
    ch = pd.read_csv(corpus_dir(corpus) / "changed_clips.csv", keep_default_na=False)
    pairs = Counter()
    for o, n in zip(ch.original_text, ch.text):
        a, b = words(o), words(n)
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
            if tag != "replace":
                continue
            src, dst = a[i1:i2], b[j1:j2]
            if len(src) == len(dst):
                pairs.update((x, y) for x, y in zip(src, dst) if is_ar(x) and is_lat(y))
            elif len(src) == 1 and is_ar(src[0]) and all(is_lat(y) for y in dst):
                pairs[(src[0], " ".join(dst))] += 1
    return pairs


def spelling_stats(train_texts, concepts):
    """concepts: Latin form -> set of Arabic-script variants. Counts the written forms of each concept."""
    uni = Counter(w for t in train_texts for w in words(t))
    big = Counter()
    multi = [l for l in concepts if " " in l]
    if multi:
        for t in train_texts:
            s = " " + " ".join(words(t)) + " "
            for l in multi:
                big[l] += s.count(" " + l + " ")
    rows = []
    for lat, ars in concepts.items():
        forms = {lat: big[lat] if " " in lat else uni[lat]}
        forms.update({a: uni[a] for a in ars})
        n = sum(forms.values())
        if n == 0:
            continue
        p = np.array([v for v in forms.values() if v]) / n
        rows.append(dict(concept=lat, occurrences=n, written_forms=int((p > 0).sum()),
                         minority_share=1 - p.max(), entropy_bits=float(-(p * np.log2(p)).sum())))
    return pd.DataFrame(rows)


def tokenizers():
    """name -> function(word) returning the decoded pieces of the word (with its leading space, no special tokens)."""
    out = {}
    try:
        from tokenizers import Tokenizer
        from huggingface_hub import snapshot_download
        w = Tokenizer.from_file(snapshot_download("openai/whisper-large-v3-turbo", allow_patterns=["tokenizer.json"]) + "/tokenizer.json")
        out["Whisper (large-v3-turbo)"] = lambda x: [w.decode([i]) for i in w.encode(" " + x, add_special_tokens=False).ids]
    except Exception as e:
        print("  Whisper tokenizer not available:", e)
    try:
        from transformers import AutoTokenizer
        q = AutoTokenizer.from_pretrained("Qwen/Qwen3-ASR-1.7B")
        out["Qwen3 (Qwen3-ASR-1.7B)"] = lambda x: [q.decode([i]) for i in q(" " + x, add_special_tokens=False).input_ids]
    except Exception as e:
        print("  Qwen tokenizer not available:", e)
    return out


def consistency(corpus, old, out, md):
    print("[7.3] orthographic consistency and tokenisation")
    pairs = harmonised_pairs(corpus)
    concepts = defaultdict(set)
    for (a, l), n in pairs.items():
        concepts[l].add(a)
    pd.DataFrame([dict(arabic_form=a, latin_form=l, clips=n) for (a, l), n in pairs.most_common()]).to_csv(out / "harmonised_word_pairs.csv", index=False)

    rows = []
    for name, c in ((old, old), (corpus, corpus)):
        tr = load_split(c, ["train"])
        for dom in ("general", "b2b", "all"):
            t = tr if dom == "all" else tr[tr.domain == dom]
            s = spelling_stats(t.text.tolist(), concepts)
            s.to_csv(out / f"spelling_{name}_{dom}.csv", index=False)
            occ = s.occurrences.sum()
            rows.append(dict(corpus=name, training_part=dom, french_words_concepts=len(s),
                             concepts_with_2plus_spellings=int((s.written_forms > 1).sum()),
                             occurrences=int(occ),
                             occurrences_in_minority_spelling_pct=100 * (s.minority_share * s.occurrences).sum() / max(occ, 1),
                             mean_entropy_bits=(s.entropy_bits * s.occurrences).sum() / max(occ, 1)))
    cons = pd.DataFrame(rows); cons.to_csv(out / "73_target_consistency.csv", index=False)

    # tokenisation of the same French words in the two scripts
    toks = tokenizers(); trows = []
    for tname, tk in toks.items():
        for (a, l), n in pairs.items():
            pa, pl = tk(a), tk(l)
            trows.append(dict(tokenizer=tname, arabic_form=a, latin_form=l, clips=n,
                              tokens_arabic=len(pa), tokens_latin=len(pl),
                              pieces_arabic="|".join(pa), pieces_latin="|".join(pl),
                              char_fragments_arabic=sum("\ufffd" in x for x in pa), char_fragments_latin=sum("\ufffd" in x for x in pl)))
    tt = pd.DataFrame(trows)
    if len(tt):
        tt.to_csv(out / "73_tokenisation_pairs.csv", index=False)
        tsum = tt.groupby("tokenizer").apply(lambda g: pd.Series(dict(
            word_pairs=len(g),
            tokens_per_word_arabic=np.average(g.tokens_arabic, weights=g.clips),
            tokens_per_word_latin=np.average(g.tokens_latin, weights=g.clips),
            latin_fewer_tokens_pct=100 * (g.tokens_latin < g.tokens_arabic).mean(),
            latin_more_tokens_pct=100 * (g.tokens_latin > g.tokens_arabic).mean(),
            byte_fragment_tokens_pct_arabic=100 * g.char_fragments_arabic.sum() / g.tokens_arabic.sum(),
            byte_fragment_tokens_pct_latin=100 * g.char_fragments_latin.sum() / g.tokens_latin.sum())),
            include_groups=False).reset_index()
        tsum.to_csv(out / "73_tokenisation_summary.csv", index=False)

    # training loss of the same configuration on v7 and v7h
    curves = []
    for c in (old, corpus):
        for d in sorted(models_dir(c).glob("[BE]_seed*")):
            p = d / "progress.json"
            if p.exists() and not d.name.endswith("_SMOKE"):
                pr = json.loads(p.read_text()); best = (pr.get("best") or {}).get("step")
                for s, l in pr["losses"]:
                    curves.append(dict(corpus=c, run=d.name, step=s, loss=l, best_step=best))
    cv = pd.DataFrame(curves)
    lrows = []
    if len(cv):
        cv.to_csv(out / "73_training_loss_v7_v7h.csv", index=False)
        for (c, r), g in cv.groupby(["corpus", "run"]):
            b = g.best_step.iloc[0] or g.step.max()
            near = g[(g.step > b - 250) & (g.step <= b)]
            lrows.append(dict(corpus=c, run=r, best_step=b, train_loss_at_best=near.loss.mean(),
                              train_loss_steps_1000_2000=g[(g.step > 1000) & (g.step <= 2000)].loss.mean()))
        fig, axes = F.plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
        for ax, run in zip(axes, ("B", "E")):
            for (c, r), g in cv[cv.run.str.startswith(run + "_")].groupby(["corpus", "run"]):
                sm = g.loss.rolling(5, min_periods=1).mean()
                ax.plot(g.step, sm, lw=1.2, color=F.BLUE if c == corpus else F.GREY, alpha=0.9,
                        label=f"{c} {r.split('_')[1]}")
            ax.set_title(f"Run {run}: training loss", loc="left", fontsize=9, color=F.INK); ax.set_xlabel("step")
            ax.legend(fontsize=7)
        F.save(fig, out / "fig_73_training_loss_v7_v7h.png")
    lt = pd.DataFrame(lrows); lt.to_csv(out / "73_training_loss_summary.csv", index=False)

    md += ["## 7.3 Orthographic consistency of training targets",
           f"{len(pairs)} distinct (Arabic-script → Latin-script) word pairs, {len(concepts)} French words, recovered from the harmonised clips.",
           "", "**Spelling consistency of those French words in the training transcripts**", md_table(cons), ""]
    if len(tt):
        md += ["**Tokenisation of the same French words in Arabic vs Latin script** (tokens per word weighted by clips; byte-fragment "
               "tokens = tokens that are only part of a character, i.e. the word was not covered by the tokenizer's vocabulary)",
               md_table(tsum), ""]
    if len(lt):
        md += ["**Training loss, same configuration and seed, v7 vs v7h** (mean of the logged losses in the 250 steps before the kept "
               "checkpoint, and between steps 1,000 and 2,000). Note: the validation WER curves of v7 and v7h are scored against "
               "different references, so only the training loss is compared here.", md_table(lt, 3), "",
               "Figure: fig_73_training_loss_v7_v7h.png", ""]


# ---------------------------------------------------------------- 7.4 OOV
def oov(corpus, part, out, md):
    print("[7.4] unseen words and domain coverage")
    tr = load_split(corpus, ["train"])
    voc = {d: set(w for t in tr[tr.domain == d].text for w in words(t)) for d in ("general", "b2b")}
    pred_dir = results_dir(corpus) / f"{part}_guard" / "predictions"
    names = systems_in(pred_dir)
    ref = read_pred(pred_dir, names[0])
    ref = ref[ref.domain == "b2b"]

    def cls(w):
        g, b = w in voc["general"], w in voc["b2b"]
        return "in general training" if g else ("only in business training" if b else "unseen in all training")

    rows, cov = [], Counter()
    for name in names:
        p = read_pred(pred_dir, name).loc[ref.index]
        for i, r in p.iterrows():
            rw, ok = ref_word_correct(r.reference, r.prediction)
            for w, k in zip(rw, ok):
                c = cls(w)
                rows.append((name, c, "French (Latin)" if is_lat(w) else "Darija (Arabic)", ref.source[i], k))
                if name == names[0]:
                    cov[(c, "all")] += 1
    d = pd.DataFrame(rows, columns=["system", "word_class", "script", "source", "correct"])
    n = sum(v for (c, s), v in cov.items())
    coverage = pd.DataFrame([dict(word_class=c, tokens=v, share_pct=100 * v / n) for (c, s), v in sorted(cov.items())])
    # share of business test tokens unseen by the training data of A (general), B (business) and E (both)
    allw = d[d.system == names[0]]
    seen = dict(A=lambda c: c == "in general training", B=None, E=lambda c: c != "unseen in all training")
    b2b_tokens = [w for t in ref.reference for w in fold(t).split()]
    unseen = pd.DataFrame([dict(training_data=k, vocabulary_types=len(v), unseen_test_tokens_pct=100 * np.mean([w not in v for w in b2b_tokens]))
                           for k, v in (("A: general", voc["general"]), ("B: business", voc["b2b"]), ("E: general + business", voc["general"] | voc["b2b"]))])
    err = d.groupby(["system", "word_class"]).correct.agg(lambda x: 100 * (1 - x.mean())).unstack().round(1)
    err = err.loc[[s for s in names if s in err.index]].reset_index()
    errs = d.groupby(["system", "script", "word_class"]).correct.agg(lambda x: 100 * (1 - x.mean())).unstack().round(1)
    errs = errs.loc[[s for s in names if s in errs.index.get_level_values(0)]].reset_index()
    coverage.to_csv(out / "74_test_word_coverage.csv", index=False); unseen.to_csv(out / "74_unseen_rate_by_training_set.csv", index=False)
    err.to_csv(out / "74_word_error_by_class.csv", index=False); errs.to_csv(out / "74_word_error_by_class_and_script.csv", index=False)
    md += ["## 7.4 Out-of-vocabulary words and domain coverage",
           f"Business {part} set, reference words after normalisation and folding (repetition guard applied).", "",
           "**Share of business test tokens never seen in each training set**", md_table(unseen), "",
           "**Business test tokens by vocabulary class**", md_table(coverage), "",
           "**Word error rate (% of reference words not recognised exactly) by class**", md_table(err, 1), "",
           "**Same, split by script**", md_table(errs, 1), ""]


# ---------------------------------------------------------------- 7.5 loops
def audio_features(path):
    y, sr = sf.read(path, dtype="float32")
    y = y.mean(axis=1) if y.ndim > 1 else y
    f = int(0.025 * sr); n = max(len(y) // f, 1)
    fr = y[: n * f].reshape(n, f) if len(y) >= f else y.reshape(1, -1)
    db = 20 * np.log10(np.sqrt((fr ** 2).mean(axis=1)) + 1e-10)
    rms = 20 * np.log10(np.sqrt((y ** 2).mean()) + 1e-10)
    return dict(level_dbfs=rms, silence_share=float((db < db.max() - 35).mean()), peak_dbfs=20 * np.log10(np.abs(y).max() + 1e-10))


def loops(corpus, part, out, md):
    print("[7.5] decoder repetition loops")
    raw_dir, g_dir = results_dir(corpus) / part / "predictions", results_dir(corpus) / f"{part}_guard" / "predictions"
    names = [s for s in systems_in(g_dir) if (raw_dir / f"{s}.csv").exists()]
    clips = load_split(corpus, [part]).set_index("id")
    rows, flagged = [], defaultdict(set)
    for name in names:
        r, g = read_pred(raw_dir, name), read_pred(g_dir, name)
        ch = [i for i in r.index if clean(r.prediction[i]) != clean(g.prediction[i])]
        for i in ch:
            flagged[i].add(name)
            rows.append(dict(system=name, id=i, domain=r.domain[i], source=r.source[i], duration=r.duration[i],
                             ref_words=len(r.reference[i].split()), raw_words=len(r.prediction[i].split()),
                             guarded_words=len(g.prediction[i].split())))
    per_sys = pd.DataFrame(rows)
    count = (per_sys.groupby("system").agg(clips=("id", "size"), b2b=("domain", lambda x: (x == "b2b").sum()),
                                           extra_words=("raw_words", "sum")).reindex(names).fillna(0).astype(int).reset_index()
             if len(per_sys) else pd.DataFrame(dict(system=names, clips=0)))
    if len(per_sys):
        count["extra_words"] = count.system.map(per_sys.assign(x=per_sys.raw_words - per_sys.guarded_words).groupby("system").x.sum()).fillna(0).astype(int)
        count["test_reference_words"] = int(sum(len(t.split()) for t in read_pred(g_dir, names[0]).reference))
    count.to_csv(out / "75_loops_per_system.csv", index=False)

    # features of every clip of the part (audio is read once; ~1-2 min on CPU)
    feats = []
    for i, r in clips.iterrows():
        try:
            f = audio_features(resolve(r.audio))
        except Exception:
            f = dict(level_dbfs=np.nan, silence_share=np.nan, peak_dbfs=np.nan)
        nw = len(clean(r.text).split())
        feats.append(dict(id=i, domain=r.domain, source=r.source, duration=r.duration, ref_words=nw,
                          words_per_sec=nw / max(r.duration, 1e-3), looped=i in flagged, systems_looping=len(flagged.get(i, ())), **f))
    ft = pd.DataFrame(feats)
    ft.drop(columns=[]).to_csv(out / "75_clip_features.csv", index=False)
    comp = []
    adapted = {i for i, s in flagged.items() if any(x.split("_seed")[0] in ("A", "B", "C", "D", "E", "Q") for x in s)}
    ft["looped_adapted"] = ft.id.isin(adapted)
    for scope, flag in (("any system", "looped"), ("our adapted models", "looped_adapted")):
      for col in ("duration", "ref_words", "words_per_sec", "level_dbfs", "peak_dbfs", "silence_share"):
        a, b = ft[ft[flag]][col].dropna(), ft[~ft[flag]][col].dropna()
        p = mannwhitneyu(a, b).pvalue if len(a) and len(b) else np.nan
        comp.append(dict(looping_for=scope, feature=col, looping_clips_median=a.median(), other_clips_median=b.median(),
                         looping_n=len(a), other_n=len(b), mannwhitney_p=p))
    comp = pd.DataFrame(comp); comp.to_csv(out / "75_loop_clip_characteristics.csv", index=False)
    bysrc = ft.groupby(["domain", "source"]).agg(clips=("id", "size"), looping=("looped", "sum")).reset_index()
    bysrc["source"] = bysrc.source.map(lambda s: SOURCE_LABEL.get(s, s))
    bysrc["looping_pct"] = 100 * bysrc.looping / bysrc.clips
    bysrc.to_csv(out / "75_loops_by_source.csv", index=False)
    if len(per_sys):
        per_sys.merge(ft[["id", "level_dbfs", "silence_share", "words_per_sec"]], on="id").merge(
            clips[["text"]].rename(columns={"text": "reference_text"}), left_on="id", right_index=True).merge(
            pd.concat([read_pred(raw_dir, s)[["prediction"]].assign(system=s) for s in names]).reset_index(), on=["id", "system"]
        ).to_csv(out / "PRIVATE_75_loop_clips_with_text.csv", index=False)
    md += ["## 7.5 Decoder repetition loops",
           f"A clip is counted as a loop when the repetition guard changed the {part} output of that system.", "",
           "**Loops per system**", md_table(count), "",
           "**Clips that looped vs all other clips, for any system and for our adapted models only** (Mann–Whitney U; silence share = 25 ms frames more than 35 dB below the clip's loudest frame)",
           md_table(comp, 3), "", "**By source**", md_table(bysrc, 1), ""]


# ---------------------------------------------------------------- 7.6 error profiles
def profiles(corpus, part, out, md):
    print("[7.6] error profiles (substitutions, deletions, insertions)")
    g_dir = results_dir(corpus) / f"{part}_guard" / "predictions"
    rows = []
    for name in systems_in(g_dir):
        d = read_pred(g_dir, name)
        for dom in ("b2b", "general"):
            x = d[d.domain == dom]; S = D = I = N = H = 0; empty = 0; longer = 0
            for r, h in zip(x.reference, x.prediction):
                r, h = fold(r), fold(h)
                if not r.split():
                    continue
                if not h.split():
                    D += len(r.split()); N += len(r.split()); empty += 1; continue
                o = jiwer.process_words(r, h)
                S += o.substitutions; D += o.deletions; I += o.insertions; N += o.substitutions + o.deletions + o.hits
                longer += len(h.split()) > len(r.split())
            rows.append(dict(system=name, domain=dom, clips=len(x), substitution_pct=100 * S / N, deletion_pct=100 * D / N,
                             insertion_pct=100 * I / N, WER=100 * (S + D + I) / N, empty_outputs=empty,
                             hyp_longer_than_ref_pct=100 * longer / len(x)))
    t = pd.DataFrame(rows); t.to_csv(out / "76_error_profiles.csv", index=False)
    md += ["## 7.6 Error profiles of encoder–decoder and LLM-based recognisers",
           f"Rates in % of reference words ({part}, repetition guard applied, Arabic variants folded).",
           "", md_table(t.sort_values(["domain", "system"]), 2), ""]


# ---------------------------------------------------------------- 6.5 rank
def rank(old, out, md):
    print("[6.5] adapter rank")
    rows, curves = [], []
    for d in sorted(models_dir(old).glob("[CDE]_seed*")):
        p = d / "progress.json"
        if not p.exists() or d.name.endswith("_SMOKE"):
            continue
        pr = json.loads(p.read_text()); info = json.loads((d / "run_info.json").read_text()) if (d / "run_info.json").exists() else {}
        best = pr.get("best") or {}
        ls = pd.DataFrame(pr["losses"], columns=["step", "loss"])
        b = best.get("step", ls.step.max())
        for e in pr["evals"]:
            curves.append(dict(run=d.name, rank=pr["rank"], **e))
        rows.append(dict(run=d.name, rank=pr["rank"], trainable_params_M=round(info.get("trainable_params", np.nan) / 1e6, 1),
                         completed=bool(info), best_step=b, last_step=pr["step"],
                         val_b2b_WER=100 * best.get("wer_b2b", np.nan), val_general_WER=100 * best.get("wer_general", np.nan),
                         val_selection_WER=100 * best.get("selection_wer", np.nan),
                         train_loss_at_best=ls[(ls.step > b - 250) & (ls.step <= b)].loss.mean()))
    t = pd.DataFrame(rows)
    known = t.dropna(subset=["trainable_params_M"])
    if len(known):
        per_rank = (known.trainable_params_M / known["rank"]).iloc[0]
        t["trainable_params_M"] = t.trainable_params_M.fillna((t["rank"] * per_rank).round(1))
    tw = results_dir(old) / "test_guard" / "table_wer.csv"
    if tw.exists() and len(t):
        w = pd.read_csv(tw); w = w[w.scope.isin(["all", "domain"])]
        w = w.assign(col="test_" + w.value + "_WER").pivot_table(index="system", columns="col", values="WER")
        t = t.merge(w, left_on="run", right_index=True, how="left")
    t.to_csv(out / "65_rank.csv", index=False)
    cv = pd.DataFrame(curves); cv.to_csv(out / "65_rank_validation_curves.csv", index=False)
    if len(cv):
        fig, axes = F.plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
        col = {8: F.AQUA, 32: F.ORANGE, 64: F.BLUE}
        for ax, k in zip(axes, ("wer_b2b", "wer_general")):
            for r, g in cv.groupby("run"):
                ax.plot(g.step, 100 * g[k], lw=1.2, marker="o", ms=2, color=col.get(g["rank"].iloc[0], F.GREY), label=f"{r} (r={g['rank'].iloc[0]})")
            ax.set_title("Validation WER (%), " + k.split("_")[1].replace("b2b", "business"), loc="left", fontsize=9, color=F.INK)
            ax.set_xlabel("step")
        axes[0].legend(fontsize=7)
        F.save(fig, out / "fig_65_rank_validation_curves.png")
    md += ["## 6.5 Adapter rank (v7 corpus; D was stopped at step 6,250 by the out-of-memory event and has no test score)",
           md_table(t, 2), "", "Figure: fig_65_rank_validation_curves.png", ""]


# ---------------------------------------------------------------- 7.7 examples
def examples(corpus, old, part, out, md):
    print("[7.7] candidate qualitative examples (public DODa clips only)")
    g_dir = results_dir(corpus) / f"{part}_guard" / "predictions"
    names = systems_in(g_dir)
    base = read_pred(g_dir, names[0])
    doda = base[base.source == "doda"].index
    tab = pd.DataFrame(dict(reference=base.reference[doda]))
    for n in names:
        tab[n] = read_pred(g_dir, n).prediction[doda]
    old_e = results_dir(old) / f"{part}_guard" / "predictions" / "E_seed42.csv"
    if old_e.exists():
        tab["E_seed42_v7"] = read_pred(old_e.parent, "E_seed42").prediction.reindex(doda)
    changed = set(pd.read_csv(corpus_dir(corpus) / "changed_clips.csv", keep_default_na=False).id)
    ok = lambda a, b: fold(clean(a)) == fold(clean(b))
    tab["has_french_word"] = tab.reference.map(lambda t: any(is_lat(w) for w in t.split()))
    tab["harmonised_clip"] = tab.index.isin(changed)
    if "E_seed42" in tab and "MoulSot-v0.3" in tab:
        e_ok = [ok(r, h) for r, h in zip(tab.reference, tab.E_seed42)]
        m_ok = [ok(r, h) for r, h in zip(tab.reference, tab["MoulSot-v0.3"])]
        tab["category"] = ["both correct" if a and b else "E correct, MoulSot wrong" if a else "MoulSot correct, E wrong" if b else "both wrong"
                           for a, b in zip(e_ok, m_ok)]
    pick = pd.concat([tab[tab.harmonised_clip], tab[tab.has_french_word & ~tab.harmonised_clip],
                      tab[tab.get("category", pd.Series("", index=tab.index)) == "MoulSot correct, E wrong"].head(15),
                      tab[tab.get("category", pd.Series("", index=tab.index)) == "E correct, MoulSot wrong"].head(15)])
    pick = pick[~pick.index.duplicated()]
    pick.reset_index().to_csv(out / "77_example_candidates_DODa_public.csv", index=False)
    md += ["## 7.7 Qualitative examples",
           f"{len(pick)} candidate DODa {part} clips (public data) in 77_example_candidates_DODa_public.csv: every harmonised clip "
           "(v7 vs v7h model outputs), clips with a French word, and clips where only one of E / MoulSot is correct. "
           "Business examples must be constructed, not copied from the business test set.",
           "", md_table(tab.category.value_counts().rename_axis("category").reset_index(name="DODa clips")) if "category" in tab else "", ""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="v7h")
    ap.add_argument("--old", default="v7")
    ap.add_argument("--part", choices=["val", "test"], default="test",
                    help="predictions already scored by 04/07; this script only reads them, it does not score the test set again")
    ap.add_argument("--only", nargs="+", choices=["consistency", "oov", "loops", "profiles", "rank", "examples"])
    a = ap.parse_args()
    out = results_dir(a.corpus) / "analysis"; out.mkdir(parents=True, exist_ok=True)
    todo = a.only or ["consistency", "oov", "loops", "profiles", "rank", "examples"]
    md = [f"# Error-analysis tables ({a.corpus}, {a.part})", ""]
    if "consistency" in todo: consistency(a.corpus, a.old, out, md)
    if "oov" in todo: oov(a.corpus, a.part, out, md)
    if "loops" in todo: loops(a.corpus, a.part, out, md)
    if "profiles" in todo: profiles(a.corpus, a.part, out, md)
    if "rank" in todo: rank(a.old, out, md)
    if "examples" in todo: examples(a.corpus, a.old, a.part, out, md)
    name = "summary.md" if not a.only else f"summary_{'_'.join(todo)}.md"
    (out / name).write_text("\n".join(md))
    print("\n".join(md))
    print("\nwritten", out)


if __name__ == "__main__":
    main()
