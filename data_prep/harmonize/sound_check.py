"""
sound_check.py: does the Latin form SOUND like the Arabic word?

The rule is to rewrite French words that are written in Arabic letters (طوموبيل -> automobile), never to
translate Darija words into French (قاميجة -> chemise is a translation: qamija does not sound like chemise).
A French loan keeps the consonants of the French word, so we compare consonant skeletons:

    طوموبيل -> t m b l        automobile -> t m b l     similarity 1.00  -> loan
    قاميجة  -> k m j          chemise    -> S m z       similarity 0.33  -> translation

`sound_score(word, latin)` returns 0..1. Used by suggest_decisions.py (low score -> suggest ✗) and to
re-check decisions already made.
"""
import re
import unicodedata
from difflib import SequenceMatcher

AR_MAP = {
    "ب": "b", "پ": "b", "ت": "t", "ط": "t", "ث": "t", "ج": "j", "ح": "", "خ": "k", "د": "d", "ض": "d",
    "ذ": "d", "ظ": "d", "ر": "r", "غ": "r", "ز": "z", "س": "s", "ص": "s", "ش": "S", "ع": "", "ف": "f",
    "ڤ": "f", "ق": "k", "ك": "k", "ڭ": "k", "گ": "k", "ل": "l", "م": "m", "ن": "n", "ه": "", "ة": "",
    "و": "", "ي": "", "ى": "", "ا": "", "أ": "", "إ": "", "آ": "", "ء": "", "ئ": "", "ؤ": "",
}
AR = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿ]")
FR_ART = re.compile(r"^(?:(?:le|la|les|un|une|des)\s+|l['’]\s*|d['’]\s*)", re.I)


# Darija spellings of French sounds are ambiguous: غ = r or g (يوغا), ج = j or g (جوجل), ب = b or v (سربي)
AR_ALT = {"غ": "rk", "ج": "jk", "ب": "bf"}


def ar_skels(w, limit=64):
    """All consonant skeletons of an Arabic word (one per reading of the ambiguous letters)."""
    w = re.sub(r"[\u064B-\u0652\u0670]", "", w)            # harakat, shadda
    outs = [""]
    for c in w:
        opts = AR_ALT.get(c, AR_MAP.get(c, ""))
        outs = [o + x for o in outs for x in (opts or [""])][:limit]
    return {re.sub(r"(.)\1+", r"\1", o.replace("z", "s")) for o in outs}


def fr_skel(t):
    t = unicodedata.normalize("NFD", t.lower().replace("ç", "s"))
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    t = re.sub(r"[^a-z]", "", t)
    for a, b in (("sch", "S"), ("ch", "S"), ("sh", "S"), ("ph", "f"), ("th", "t"), ("qu", "k"), ("gu", "k"),
                 ("tion", "sion"), ("x", "ks")):
        t = t.replace(a, b)
    t = re.sub(r"c(?=[eiy])", "s", t)
    t = re.sub(r"g(?=[eiy])", "j", t)
    t = re.sub(r"(?<=[aeiouy])s(?=[aeiouy])", "z", t)      # chemise -> z
    t = t.replace("c", "k").replace("q", "k").replace("g", "k").replace("p", "b").replace("v", "f")
    t = re.sub(r"[aeiouyhw]", "", t).replace("z", "s")
    return re.sub(r"(.)\1+", r"\1", t)


def split(word, latin):
    """Arabic stem (prefix/article removed) and the French stem of `latin`."""
    toks = latin.split()
    pre = ""
    while toks and AR.search(toks[0]):
        pre += toks.pop(0)
    fr = " ".join(toks)
    fr = FR_ART.sub("", fr)
    stem = word
    hz = lambda x: x.replace("أ", "ا").replace("إ", "ا")
    if pre and hz(word).startswith(hz(pre)):
        stem = word[len(pre):]
    elif not pre and re.match(r"^(?:le|la|les|l['’])", latin.strip(), re.I) and word[:2] in ("لا", "لو", "لي"):
        stem = word[2:] if not latin.lower().startswith("l'") else word[1:]
    elif not pre and word.startswith("ال") and len(word) >= 4:
        stem = word[2:]
    return stem, fr


def sound_score(word, latin):
    if not latin or not latin.strip():
        return None
    stem, fr = split(word, latin)
    A, f = ar_skels(stem), fr_skel(fr)
    if not any(A) or not f:
        return None
    ffs = {f, re.sub(r"[stdksbr]$", "", f), re.sub(r"ks$", "", f)}   # French silent final consonant (draps, prix)
    if "j" in f:
        ffs |= {x.replace("j", "k") for x in ffs}            # English g: gin, Google
    best = 0.0
    for ff in ffs:
        for aa in A | {re.sub(r"^l", "", a) for a in A}:     # assimilated article left in the stem
            best = max(best, SequenceMatcher(None, aa, ff).ratio())
    return round(best, 2)


if __name__ == "__main__":
    for w, l in [("طوموبيل", "automobile"), ("لقاميجة", "ل chemise"), ("ليزار", "les draps"), ("سبيطار", "hôpital"),
                 ("الفاكتورة", "ال facture"), ("الشكلاط", "ال chocolat"), ("كيطمة", "survêtement"), ("البولة", "ال ampoule"),
                 ("السانسور", "ال ascenseur"), ("سمنطا", "ceinture"), ("الغوز", "ال rose"), ("لوطيل", "l'hôtel")]:
        print(w, l, sound_score(w, l))
