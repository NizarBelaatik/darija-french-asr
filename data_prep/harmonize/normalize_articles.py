"""
normalize_articles.py: one article rule for the suggested Latin forms in review_words.csv.

Rule (same as the script convention: Darija in Arabic, French in Latin):
  * Darija article / clitics are Darija -> they stay in Arabic, exactly as written in the word:
        الماتش -> ال match     فالماتش -> فال match     للبيرو -> لل bureau     لكليان -> ل client
  * a French article spelled in Arabic (لا / لو / لي ...) was spoken in French -> French article:
        لاصال -> la salle      لوطيل -> l'hôtel
  * no article -> no article:  فيلم -> film

Gemini/Claude suggested a French article everywhere (le match), which guesses gender and adds a word that
was not spoken; earlier manual decisions mixed four forms. This script:
  * rewrites `latin` (the suggestion that ✓ applies) of every row;
  * rewrites decisions that are 'ok' or a custom Latin form only in their article part (the French stem the
    reviewer chose is kept); 'no', 'later' and empty decisions are left alone;
  * logs every changed decided row to article_changes.csv so the reviewer can re-check them.

    python normalize_articles.py --set doda            # dry run: prints what would change
    python normalize_articles.py --set doda --write
"""
import argparse, os, re, shutil, sys

import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "harmonize")
AR = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿ]")
FR_ART = re.compile(r"^(?:(?:le|la|les)\s+|l['’]\s*)", re.I)


def split_latin(s):
    """'ف le match' -> (['ف'], 'match'); stem = Latin part without its French article."""
    toks = s.split()
    pre = []
    while toks and AR.search(toks[0]):
        pre.append(toks.pop(0))
    rest = " ".join(toks)
    if not rest or AR.search(rest):
        return None
    art = FR_ART.match(rest)
    return pre, rest[art.end():] if art else rest, bool(art)


def normalize(word, form, fallback=""):
    """New form for `word` given a suggested/custom `form`; None if the form is not a simple Latin noun form.
    The Arabic prefix is read from the word itself; the form only gives the French stem (and article)."""
    p = split_latin(form)
    if p is None:
        return None
    pre, stem, had_art = p
    if not stem:
        return None
    w = word
    if w.startswith("ال") and len(w) >= 4:                       # الماتش (not الو = allô)
        return f"ال {stem}"
    if w[0] in "فبوكد" and w[1:3] == "ال" and (pre or had_art):                      # فالماتش بالشكلاط
        return f"{w[:3]} {stem}"
    if w.startswith("لل"):                                       # للبيرو = ل + لبيرو
        return f"لل {stem}"
    if w[0] in "فبوكد" and w[1:2] == "ل" and w[2:3] not in ("ا", "و", "ي", ""):   # فلبيرو
        return f"{w[:2]} {stem}"
    if w[:2] in ("لا", "لو", "لي"):                              # French article spoken: لاصال لوطيل
        for src in (form, fallback):
            q = split_latin(src) if src else None
            if q and q[2]:
                art = FR_ART.match(src.split(None, len(q[0]))[-1] if q[0] else src).group(0)
                return art + stem
        return stem
    if w[0] == "ل" and w[1:2] not in ("ا", "و", "ي", ""):         # assimilated Darija article: لكليان
        return f"ل {stem}"
    hz = lambda t: t.replace("أ", "ا").replace("إ", "ا")
    pj = hz("".join(pre))
    if pj and hz(w).startswith(pj):                              # clitic Gemini separated: فبلاصة -> ف place
        return f"{w[:len(pj)]} {stem}"
    return stem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="doda", choices=["doda", "ours"])
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    f = os.path.join(ROOT, a.set, "review_words.csv")
    rv = pd.read_csv(f, keep_default_na=False, dtype=str)

    log, n_sugg = [], 0
    for i, r in rv.copy().iterrows():
        new = normalize(r.word, r.latin)
        if new and new != r.latin:
            rv.at[i, "latin"] = new; n_sugg += 1
        dec = r.decision.strip()
        if dec.lower() in ("", "no", "later"):
            continue
        src = r.latin if dec.lower() == "ok" else dec
        nd = normalize(r.word, src, r.latin)
        if dec.lower() == "ok":
            if new and new != r.latin:
                log.append(dict(word=r.word, before=r.latin, after=new, decision="ok"))
        elif nd and nd != dec:
            rv.at[i, "decision"] = nd
            log.append(dict(word=r.word, before=dec, after=nd, decision="custom"))

    lg = pd.DataFrame(log, columns=["word", "before", "after", "decision"])
    print(f"{a.set}: {n_sugg} suggestions rewritten; {len(lg)} already-decided words changed")
    print(lg.to_string(index=False) if len(lg) else "")
    ex = rv[rv.decision.str.strip() == ""].head(25)[["word", "latin"]]
    print("\nsample of new suggestions:\n" + ex.to_string(index=False))
    if a.write:
        bk = f.replace(".csv", ".before_articles.csv")
        if not os.path.exists(bk):                 # keep the first (pre-normalisation) backup
            shutil.copy(f, bk)
        tmp = f + ".tmp"
        rv.to_csv(tmp, index=False, encoding="utf-8-sig")
        os.replace(tmp, f)
        lg.to_csv(os.path.join(ROOT, a.set, "article_changes.csv"), index=False, encoding="utf-8-sig")
        print(f"written {f} (backup .before_articles.csv)")
    else:
        print("\ndry run: add --write")


if __name__ == "__main__":
    sys.exit(main())
