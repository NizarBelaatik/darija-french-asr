"""
certainty.py: how sure is each suggestion? Calibrated on the reviewer's own decisions.

Each word gets the FIRST rule that applies; the rule gives the suggestion (ok / no) and a reason.
The certainty of a rule is how often the reviewer agreed with it on the words already decided
(the family rule is measured leave-one-out). It is recomputed every time, so it improves as more words are decided.

    from certainty import assign            # used by suggest_decisions.py
    python certainty.py                     # prints the table of rules with their measured accuracy
"""
import re

import pandas as pd

from audit_decisions import stem_key
from sound_check import sound_score

FEM = re.compile(r"[ةا]$")                 # Darija feminine / integrated ending: كارطة, طوموبيلا


def rule(r, fam, keep_ar=(), convert=()):
    """(rule id, suggestion, reason) for one row; fam = decision of the other forms of the word, or ''."""
    lat, snd = r["latin"].strip(), r["_snd"]
    if not lat:
        return "empty", "no", "no Latin form"
    if snd is not None and snd < 0.6:
        return "translation", "no", "the Latin form does not sound like the word (translation)"
    if r["label"] == "hybrid":
        return "hybrid", "no", "Darija verb / plural on a French stem"
    if fam:
        return "family", fam, "you decided the other forms of this word the same way"
    if r["word"] in keep_ar:
        return "my-keep", "no", "old loan integrated in Darija (list proposed by a language model)"
    if r["word"] in convert:
        return "my-convert", "ok", "brand / English / foreign food word (list proposed by a language model)"
    if r["label"] == "french" and r["integrated"] == "False" and snd is not None and snd >= 0.85:
        return "fr-clear", "ok", "plain French word, sounds the same"
    if r["label"] == "french" and FEM.search(r["word"]):
        return "fr-fem", "no", "Darija ending ة/ا: integrated loan"
    if r["label"] == "french" and snd is not None and snd >= 0.85:
        return "fr-loan", "ok", "French loan, sounds the same"
    if r["label"] == "french":
        return "fr-weak", "ok", "French, but the sound match is weak"
    return "unclear", "no", "unclear word"


def families(rv, exclude=None):
    """stem -> 'ok' / 'no' when all decided (non-hybrid) forms agree."""
    dl = rv.decision.str.strip().str.lower()
    d = rv[~dl.isin(["", "later"]) & (rv.label != "hybrid")]
    if exclude is not None:
        d = d.drop(index=exclude, errors="ignore")
    st = [stem_key(l if x.strip().lower() in ("ok", "no") else x) for l, x in zip(d.latin, d.decision)]
    conv = dl[d.index] != "no"
    g = pd.DataFrame(dict(stem=st, conv=conv.values)).dropna().groupby("stem").conv
    return g.agg(lambda c: "ok" if c.all() else "no" if not c.any() else "").to_dict()


def assign(rv, keep_ar=(), convert=()):
    """Adds columns rule, suggest, why, certainty (0-100) to rv (a review_words DataFrame)."""
    rv = rv.copy()
    rv["_snd"] = [sound_score(w, l) for w, l in zip(rv.word, rv.latin)]
    rv["_stem"] = rv.latin.map(stem_key)
    dl = rv.decision.str.strip().str.lower()
    decided = rv.index[~dl.isin(["", "later"])]
    fam_all = families(rv)
    out = []
    for i, r in rv.iterrows():
        fam = fam_all.get(r["_stem"], "") if r["_stem"] else ""
        if i in decided and fam:                      # leave-one-out for words already decided
            fam = families(rv, exclude=[i]).get(r["_stem"], "") if r["_stem"] else ""
        out.append(rule(r, fam, keep_ar, convert))
    rv["rule"], rv["suggest"], rv["why"] = zip(*out)
    # measured accuracy of each rule on the decided words
    d = rv.loc[decided]
    agree = (d.suggest == "no") == (dl[decided] == "no")
    acc = agree.groupby(d.rule).agg(["mean", "size"])
    # a rule the reviewer disagreed with more often than not (10+ decisions) flips its suggestion
    flip = {rl for rl in acc.index if acc.loc[rl, "size"] >= 10 and acc.loc[rl, "mean"] < 0.5
            and rl not in ("empty", "translation", "family")}
    for rl in flip:
        m = rv.rule == rl
        rv.loc[m, "suggest"] = rv.loc[m, "suggest"].map({"ok": "no", "no": "ok"})
        rv.loc[m, "why"] = rv.loc[m, "why"] + " (you usually decided the other way)"
        acc.loc[rl, "mean"] = 1 - acc.loc[rl, "mean"]
    prior = {"my-keep": .7, "my-convert": .75, "empty": .95, "translation": .9, "hybrid": .9, "family": .9, "fr-clear": .95, "fr-fem": .6,
             "fr-loan": .75, "fr-weak": .5, "unclear": .5}
    def cert(rl):                                     # shrink small samples toward the prior (5 pseudo-decisions)
        m, n = (acc.loc[rl, "mean"], acc.loc[rl, "size"]) if rl in acc.index else (0, 0)
        return round(100 * (m * n + prior[rl] * 5) / (n + 5))
    rv["certainty"] = rv.rule.map(cert)
    return rv.drop(columns=["_snd", "_stem"]), acc


if __name__ == "__main__":
    import os
    ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "harmonize")
    for s in ("doda", "ours"):
        rv = pd.read_csv(os.path.join(ROOT, s, "review_words.csv"), keep_default_na=False, dtype=str)
        from suggest_decisions import KEEP_AR, CONVERT
        rv, acc = assign(rv, KEEP_AR, CONVERT)
        todo = rv[rv.decision.str.strip() == ""]
        t = acc.rename(columns={"mean": "you agreed", "size": "decided"})
        t["you agreed"] = (100 * t["you agreed"]).round().astype(int).astype(str) + "%"
        t["certainty"] = rv.groupby("rule").certainty.first()
        t = t.join(todo.groupby("rule").size().rename("undecided"), how="outer").fillna(0)
        print(f"== {s}\n{t.sort_values('certainty', ascending=False).to_string()}\n")
