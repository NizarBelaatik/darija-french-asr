"""
00_make_harmonized_corpus.py: builds corpus v7h = corpus v7 with French written in Latin script everywhere.

Same clips, same audio, same groups, SAME train/val/test parts as v7 (the split is copied, not re-drawn),
so every v7 vs v7h difference comes from the text only.

Input: the validated word decisions applied by data_prep/harmonize/harmonize_doda.py:
    data/harmonize/doda/harmonized.csv   (python harmonize_doda.py apply)
    data/harmonize/ours/harmonized.csv   (python harmonize_doda.py --set ours apply)

    python 00_make_harmonized_corpus.py --corpus v7h --src v7
    python 00_make_harmonized_corpus.py --corpus v7h --src v7 --only doda   # if ours is not validated yet

It refuses to rebuild a corpus that already has trained models: those models would no longer match the text.
"""
import argparse, datetime, json, re, shutil

import pandas as pd

import config as C
from common import ASR_ROOT, corpus_dir, die, load_split, models_dir, sentence_key, sha256

HARMONIZE = ASR_ROOT / "data" / "harmonize"
CORPUS_COLS = ["id", "audio", "text", "source", "domain", "channel", "group_key", "duration", "md5"]
_A, _L = "\u0621-\u064a\u066e-\u06d3\u06fa-\u06ff\u0750-\u077f\u08a0-\u08ff", "A-Za-zÀ-ÿœæŒÆ"   # letters only (not ، ؟)
GLUED = rf"[{_A}][{_L}]|[{_L}][{_A}]"


def unglue(t):
    """'فgarage' -> 'ف garage', 'كتimportيو' -> 'كت import يو' (space at every Arabic/Latin boundary in a word)."""
    t = re.sub(rf"(?<=[{_A}])(?=[{_L}])", " ", t)
    return re.sub(rf"(?<=[{_L}])(?=[{_A}])", " ", t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="v7h", help="name of the new corpus")
    ap.add_argument("--src", default="v7", help="locked corpus to copy the split from")
    ap.add_argument("--only", nargs="+", default=["doda", "ours"], choices=["doda", "ours"])
    a = ap.parse_args()

    dst = corpus_dir(a.corpus)
    if any(models_dir(a.corpus).glob("*_seed*")):
        die(f"models already trained on {a.corpus}; rebuilding would change their text. Use a new --corpus name.")

    split = load_split(a.src, ["train", "val", "test"])          # checks v7's lock
    src_lock = json.loads((corpus_dir(a.src) / "split.lock.json").read_text())

    sources_used, report = {}, []
    split["original_text"] = split.text
    for name in a.only:
        f = HARMONIZE / name / "harmonized.csv"
        if not f.exists():
            die(f"{f} not found: run  harmonize_doda.py --set {name} apply  first")
        h = pd.read_csv(f, keep_default_na=False)
        rev = pd.read_csv(HARMONIZE / name / "review_words.csv", keep_default_na=False)
        decided = int((rev.decision.str.strip() != "").sum())
        if f.stat().st_mtime < (HARMONIZE / name / "review_words.csv").stat().st_mtime:
            die(f"{name}: review_words.csv changed after the last apply. Run apply again.")
        missing = set(h.id) - set(split.id)
        removed_f = corpus_dir(a.src) / "removed_for_sentence_overlap.csv"
        removed = set(pd.read_csv(removed_f).id) if removed_f.exists() else set()
        if missing & removed:                      # removed from v7 on purpose (sentence shared across parts)
            print(f"{name}: {len(missing & removed)} clips skipped, removed from {a.src} for sentence overlap")
            h = h[~h.id.isin(removed)]
            missing -= removed
        if missing:
            die(f"{name}: {len(missing)} ids of harmonized.csv are not in {a.src}")
        new = dict(zip(h.id, h.new_text))
        m = split.id.isin(new)
        split.loc[m, "text"] = split.loc[m, "id"].map(new)
        sources_used[name] = dict(file=str(f.relative_to(ASR_ROOT)), sha256=sha256(f),
                                  words_reviewed=len(rev), words_decided=decided)

    # A Darija clitic glued to a French word (فgarage, وle, كتimportيو) is written with a space, like the
    # harmonised words (ف garage): one form per word for the model. Only the script boundary changes.
    glued = split.text.str.contains(GLUED)
    split.loc[glued, "text"] = split.loc[glued, "text"].map(unglue)
    glued_clips = int(glued.sum())
    print(f"{glued_clips} clips had a clitic glued to a French word; a space was added at the script boundary")

    split["changed"] = split.text != split.original_text
    for (src, part), g in split.groupby(["source", "part"]):
        report.append(dict(source=src, part=part, clips=len(g), changed=int(g.changed.sum())))

    # Two different sentences can become identical after harmonisation: check the sentence lock still holds.
    def overlaps(texts):            # same definition as 02_make_split.py
        k = texts.map(sentence_key)
        long = k.str.split().str.len() >= C.MIN_WORDS_SENTENCE_LOCK
        n = split[long].groupby(k[long]).part.nunique()
        return set(n[n > 1].index)
    leak_keys = overlaps(split.text) - overlaps(split.original_text)
    leaks = len(leak_keys)

    dst.mkdir(parents=True, exist_ok=True)
    split[CORPUS_COLS].to_csv(dst / "corpus.csv", index=False)
    cols = [c for c in pd.read_csv(corpus_dir(a.src) / "split.csv", nrows=0).columns]
    split[cols].to_csv(dst / "split.csv", index=False)
    lock = dict(split_sha256=sha256(dst / "split.csv"), corpus_sha256=sha256(dst / "corpus.csv"),
                created=datetime.datetime.now().isoformat(timespec="seconds"), seed=src_lock.get("seed"),
                forced_reason=None,
                derived_from=dict(corpus=a.src, split_sha256=src_lock["split_sha256"], harmonization=sources_used))
    (dst / "split.lock.json").write_text(json.dumps(lock, indent=2))
    for f in ("build_report.json", "split_report.json"):          # same clips and parts as the source corpus
        if (corpus_dir(a.src) / f).exists():
            shutil.copy(corpus_dir(a.src) / f, dst / f)
    rep = dict(source_corpus=a.src, sets=sources_used, by_source_part=report,
               clips_changed=int(split.changed.sum()), clips=len(split), glued_clitic_clips_split=glued_clips,
               new_cross_part_sentence_overlaps=leaks,
               new_overlap_sentences=sorted(leak_keys))
    (dst / "harmonize_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    split[split.changed][["id", "source", "part", "original_text", "text"]].to_csv(dst / "changed_clips.csv", index=False)

    print(pd.DataFrame(report).pivot(index="source", columns="part", values="changed").fillna(0).astype(int))
    print(f"{rep['clips_changed']} of {len(split)} clips changed -> {dst}")
    if leaks:
        print(f"WARNING: harmonisation made {leaks} sentences (4+ words) appear in two parts; see harmonize_report.json\n"
              "  (a sentence of 3 words may repeat across parts by design; ungluing ف/و can make it 4 words)")
    else:
        print("sentence lock: no new cross-part overlaps")


if __name__ == "__main__":
    main()
