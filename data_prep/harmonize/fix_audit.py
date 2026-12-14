"""
fix_audit.py: applies the audit_decisions.py fixes agreed for the paper (2026-11-16).
Every change is logged to <set>/audit_fixes.csv and the file before the fixes is kept as
review_words.before_audit.csv, so any fix can be reverted by hand.

    python fix_audit.py            # dry run
    python fix_audit.py --write
Rules
  * article/form: a validated form follows normalize_articles.py (Darija article/clitic in Arabic, exactly as in
    the word; no French article that was not spoken)
  * family: a word decided against the majority of its family (by occurrences) takes the majority decision; deliberate
    exceptions are left alone (ة/ا ending loans, Arabic plurals/adjectives, Arabic month names)
  * translation: a validated form that translates instead of transcribing is replaced
"""
import argparse, os, shutil
import pandas as pd
from normalize_articles import normalize

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "harmonize")

FIX = {
    "doda": {
        # family majority
        "فالطوبيس": "ok", "دالطوبيس": "ok", "بالطوبيس": "ok",   # الطوبيس ✓ is 14 of 18 occurrences
        "البار": "ok", "لبوتون": "ok", "البواطا": "ok", "كود": "ok", "فرشيطة": "ok",
        "ايس": "ok", "ماساج": "ok", "فالماتش": "ok", "الصالير": "ok",
        # translation
        "كمبيوتر": "computer",
        # article / form (agreed rule)
        "شارج": "charge", "ڭلاس": "glace", "سليد": "slides", "لويكاند": "le week-end",
        "الاسنسور": "ال ascenseur", "السانسول": "ال ascenseur", "السنسول": "ال ascenseur",
        "الشارج": "ال charge", "الفاميلا": "ال famille", "الانترنيت": "ال internet",
        "الجاكيطة": "ال jaquette", "الدجاكيطة": "ال jaquette", "المدام": "ال madame", "النيلو": "ال nylon",
        "العتروسة": "ال trousse", "بالصالير": "بال salaire", "فالجراج": "فال garage", "فالڭراج": "فال garage",
        "فالصالير": "فال salaire", "لڭوما": "ل gomme", "للسيرك": "لل cirque",
    },
    "ours": {
        "التليفون": "no",                                  # 5 of 6 forms kept Arabic
        "الفيديو": "ok",
    },
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    for s, fx in FIX.items():
        f = os.path.join(ROOT, s, "review_words.csv")
        rv = pd.read_csv(f, keep_default_na=False, dtype=str)
        log = []
        for w, new in fx.items():
            m = rv.word == w
            if not m.any():
                print(f"{s}: {w} not found"); continue
            i = rv.index[m][0]
            old = rv.at[i, "decision"]
            if new == "ok":                         # ✓ applies `latin`: make sure it follows the article rule
                n = normalize(w, rv.at[i, "latin"]) or rv.at[i, "latin"]
                if n != rv.at[i, "latin"]:
                    new = n
            if old != new:
                rv.at[i, "decision"] = new
                log.append(dict(word=w, before=old, after=new, latin=rv.at[i, "latin"]))
        lg = pd.DataFrame(log)
        print(f"\n{s}: {len(lg)} decisions changed"); print(lg.to_string(index=False))
        if a.write and len(lg):
            bk = f.replace(".csv", ".before_audit.csv")
            if not os.path.exists(bk):
                shutil.copy(f, bk)
            rv.to_csv(f + ".tmp", index=False, encoding="utf-8-sig"); os.replace(f + ".tmp", f)
            lg.to_csv(os.path.join(ROOT, s, "audit_fixes.csv"), index=False, encoding="utf-8-sig")
    if not a.write:
        print("\ndry run: add --write")


if __name__ == "__main__":
    main()
