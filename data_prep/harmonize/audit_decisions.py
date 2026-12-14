"""
audit_decisions.py: consistency check of the reviewer's decisions before `apply`.

    python audit_decisions.py --set doda      (writes data/harmonize/<set>/audit.csv)

Checks
  1 translation   validated form does not sound like the Arabic word (sound_check.py < 0.6)
  2 inconsistent  the same French word (same stem) is converted in one form and kept Arabic in another
                  (طوموبيل ✗ but فطوموبيل ✓): the model would see both scripts for one word.
                  Hybrids are left out: a converted singular with a Darija plural kept Arabic is the rule.
  3 article       a validated form does not follow the article rule (normalize_articles.py)
  4 hybrid        a word with Darija morphology (label hybrid) was converted
  5 form          validated Latin form is empty, still contains Arabic after the prefix, or the prefix
                  does not match the start of the Arabic word
"""
import argparse, os, re

import pandas as pd

from normalize_articles import normalize, split_latin
from sound_check import sound_score

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "harmonize")
AR = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿ]")


def stem_key(form):
    p = split_latin(form)
    if not p:
        return None
    s = p[1].lower()
    s = re.sub(r"[^a-zàâçéèêëîïôûùüÿœæ' -]", "", s).strip()
    s = re.sub(r"(s|x)$", "", s)                    # plural
    return s or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="doda", choices=["doda", "ours"])
    a = ap.parse_args()
    rv = pd.read_csv(os.path.join(ROOT, a.set, "review_words.csv"), keep_default_na=False, dtype=str)
    d = rv.decision.str.strip()
    dl = d.str.lower()
    rv["kind"] = dl.where(dl.isin(["ok", "no", "later", ""]), "edited")
    rv["final"] = [l if k == "ok" else (x if k == "edited" else "") for l, x, k in zip(rv.latin, d, rv.kind)]
    rv["proposed"] = [f or l for f, l in zip(rv.final, rv.latin)]          # what a ✓ would have written
    conv = rv.kind.isin(["ok", "edited"])
    issues = []

    def add(r, check, detail):
        issues.append(dict(check=check, word=r.word, decision=r.decision, form=r.final or r.latin,
                           label=r.label, count=r["count"], detail=detail))

    for _, r in rv[conv].iterrows():
        f = r.final
        sc = sound_score(r.word, f)
        if sc is not None and sc < 0.6:
            add(r, "1 translation", f"sounds alike {sc}")
        n = normalize(r.word, f, r.latin)
        if n and n != f:
            add(r, "3 article", f"rule gives: {n}")
        if r.label == "hybrid":
            add(r, "4 hybrid", "Darija morphology converted")
        p = split_latin(f)
        if not f.strip() or p is None:
            add(r, "5 form", "Latin part missing or contains Arabic")
        else:
            pre = "".join(p[0]).replace("أ", "ا")
            if pre and not r.word.replace("أ", "ا").startswith(pre):
                add(r, "5 form", f"prefix '{pre}' is not the start of the word")

    # 2: same French stem, decided both ways
    dec = rv[rv.kind.isin(["ok", "edited", "no"]) & (rv.label != "hybrid")].copy()   # Darija plural/verb ✗ is expected
    dec["stem"] = dec.proposed.map(stem_key)
    for st, g in dec.dropna(subset=["stem"]).groupby("stem"):
        if g.kind.isin(["ok", "edited"]).any() and (g.kind == "no").any():
            ks = " | ".join(f"{w}:{'✗' if k == 'no' else '✓'}" for w, k in zip(g.word, g.kind))
            for _, r in g.iterrows():
                add(r, "2 inconsistent", f"'{st}': {ks}")
    # 2b: undecided words whose stem is already decided -> show what the rest of the family got
    todo = rv[rv.kind == ""].copy()
    todo["stem"] = todo.latin.map(stem_key)
    fam = dec.dropna(subset=["stem"]).groupby("stem").kind.agg(lambda k: "✓" if k.isin(["ok", "edited"]).all()
                                                                else "✗" if (k == "no").all() else "mixed")
    todo["family"] = todo.stem.map(fam)

    out = pd.DataFrame(issues, columns=["check", "word", "decision", "form", "label", "count", "detail"])
    out = out.drop_duplicates().sort_values(["check", "detail", "word"])
    out.to_csv(os.path.join(ROOT, a.set, "audit.csv"), index=False, encoding="utf-8-sig")
    print(f"{a.set}: {int(conv.sum())} converted, {int((rv.kind == 'no').sum())} kept Arabic, "
          f"{int((rv.kind == 'later').sum())} later, {int((rv.kind == '').sum())} undecided")
    print(out.check.value_counts().sort_index().to_string() if len(out) else "no issues")
    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 70)
    for c, g in out.groupby("check"):
        print(f"\n== {c} ({len(g)})")
        print(g[["word", "decision", "form", "label", "detail"]].to_string(index=False))
    f = todo.family.value_counts().to_dict()
    print(f"\nundecided words whose word family is already decided: {f}")
    return todo


if __name__ == "__main__":
    main()
