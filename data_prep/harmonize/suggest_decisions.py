"""
suggest_decisions.py: pre-fills a `suggest` column (ok / no) in review_words.csv so the reviewer can work by
groups in review_app.py (filter "Suggestion", select page, bulk ✓ or ✗, fix the few wrong rows).

A suggestion is NOT a decision: apply only uses the `decision` column, which only the reviewer fills.

Defaults follow the reviewer's first ~160 decisions:
  * label french           -> ok  (convert to Latin)
  * label hybrid / unclear -> no  (stay Arabic; Darija morphology on a French stem, or not French)
Exceptions:
  * family: an undecided word follows the reviewer's decisions on other forms of the same French word
    (فالطوموبيل follows طوموبيل); mixed families are left to the defaults;
  * KEEP_AR: French loans fully integrated in Darija (Darija spelling, ة ending, Arabic plural, or a word that
    is also Arabic) stay in Arabic, like the reviewer's بلاصة, طاكسي, طوموبيل, كارطة, تيليفون, سبيطار;
  * SOUND: the Latin form must SOUND like the Arabic word (sound_check.py). Below SOUND_MIN it is a
    translation of a Darija word (قاميجة -> chemise), not a French word written in Arabic -> ✗;
  * CONVERT: unclear words that are clear foreign words (brands, English, food/drink names).

    python suggest_decisions.py --set doda
"""
import argparse, os

import pandas as pd

from sound_check import sound_score

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "harmonize")

KEEP_AR = set("""
طوموبيلا الكارطا كليان فطوموبيل الطابلة سبيطار فرملي برطمة وشلاضة لبلاصة طابلة الطاكسي طونوبيلا
بالفورشيطة للطاكسي الفورشيطة الدكتور بطوموبيل والفرماج فرماج فبرطمة المليار لبيرة والبيرة فرملية فطبلة
التلفون تليفون فتيليفون الصبيطار لطاكسي فالصالير بالصالير للبرطمة بالطوموبيل فالطونوبيل الطونوبيلا
بالكارطة فالدوش فالتلفازة الكروسة كروسة الباربا الباربة كبوط الكسرونة الماكينة البولة اللمبة الصابونة
الغاز كليما فبراير مارس ابريل أڤريل شتنبر نونبر الغوز كيطمة العتروسة الكوميدية الدرامية الافلام سينمائي
فالرويضة هستيرية صالة والقارو بالقري ليزار شهرجي طولانطي الكارتة فكارطونة الكارطونة
""".split())

CONVERT = set("""
فايسبوك الإيميل إمايل امايل الإيمايل جوجل قوقل غوغل بجوجل يوتوب اليوتوب انستغرام فانستغرام الكمبيوتر
كمبيوتر ايباد كابوتشينو فودكا مارتيني سانڭريا كايپيرينها براندي هامبرغر كوكيز الكوكيز بوكر الدولار
البانجو الفريسبي الكوكتيلات بوب پوپ ساندويتش ميديا للويكاند لويكاند السالمون سالمون والسلامون فانيلا
الايسكريم جوكر كاريوكي الكرواوكي للكرواكي بينڭو هيپّي الغولف القولف كومبو هالوين الريمونتادا روتفيلر
امريكانو كاميرامان شيراسهي الشيراسهي فانتا بولو ڭين ويك اند الانجليش الانجلش بالانجليش فماستر السوشل
فالسوشل الكواليتي المونادا سكوت لباريس فيجل تريب أدفيزور كوردن والهيب هوب بتوبينز بالطيهاي الايس
مانڭو كيكات بورڭر
""".split())

SOUND_MIN = 0.6
LATIN_FIX = {"كالكولاتريس": "calculatrice", "لويكاند": "ل week-end"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="doda", choices=["doda", "ours"])
    a = ap.parse_args()
    f = os.path.join(ROOT, a.set, "review_words.csv")
    rv = pd.read_csv(f, keep_default_na=False, dtype=str)
    for w, lat in LATIN_FIX.items():
        rv.loc[(rv.word == w) & (rv.decision.str.strip() == ""), "latin"] = lat
    from certainty import assign                  # rules + certainty measured on the reviewer's decisions
    form = [l if d.strip().lower() in ("", "ok", "no", "later") else d for l, d in zip(rv.latin, rv.decision)]
    sc = [sound_score(w, x) for w, x in zip(rv.word, form)]
    rv["sound"] = ["" if v is None else f"{v:.2f}" for v in sc]
    low = pd.Series([v is not None and v < SOUND_MIN for v in sc], index=rv.index)
    out, acc = assign(rv.drop(columns=[c for c in ("rule", "suggest", "why", "certainty", "family") if c in rv]),
                      KEEP_AR, CONVERT)
    for c in ("rule", "suggest", "why", "certainty"):
        rv[c] = out[c].astype(str)
    rv = rv.drop(columns=["family"], errors="ignore")
    tmp = f + ".tmp"
    rv.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, f)
    todo = rv[rv.decision.str.strip() == ""]
    print(f"{a.set}: suggestions for {len(todo)} undecided words:", todo.suggest.value_counts().to_dict())
    print(pd.crosstab(todo.label, todo.suggest))
    print("certainty of the undecided suggestions:",
          pd.cut(todo.certainty.astype(int), [0, 69, 89, 94, 100], labels=["<70", "70-89", "90-94", "95-100"]).value_counts().sort_index().to_dict())
    print(f"{int(low[todo.index].sum())} undecided words look like translations (sound < {SOUND_MIN}) -> suggest ✗")
    dec = rv.decision.str.strip().str.lower()
    bad = rv[low & ~dec.isin(["", "no", "later"])]
    if len(bad):
        print("ALREADY VALIDATED but look like translations, please re-check:")
        print(bad[["word", "latin", "decision", "sound"]].to_string(index=False))
    unknown = (KEEP_AR | CONVERT) - set(rv.word)
    if unknown and a.set == "doda":
        print("not in the list (typo?):", " ".join(sorted(unknown)))

if __name__ == "__main__":
    main()
