"""data_stats.py: every number about the data, saved next to the corpus and next to each trained model.

    python data_stats.py --corpus v7h          -> data/<corpus>/data_stats.json + data_stats_*.csv

Also called by 03_train.py, which writes the stats of the exact clips a run trained and validated on
(models/<corpus>/<run>/data_stats.json) and the list of those clips (train_clips.csv, val_clips.csv).

Per part (train / val / test) and per domain, source, channel and group (speaker):
clips, hours, mean / median / max clip length, words, words per clip, distinct words, words in Arabic script,
words in Latin script, clips with both scripts (code-switched), clips with no Latin word.
For a harmonised corpus (v7h) also: clips whose text changed, per part and source.
Script counts describe our transcripts; they are not a measure of how much French people speak.
"""
import argparse, json, re

import numpy as np
import pandas as pd

from common import clean, corpus_dir, load_split, sha256

AR = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿ]")
LAT = re.compile(r"[a-zà-ÿœæ]")


def _script(w):
    a, l = bool(AR.search(w)), bool(LAT.search(w))
    return "mixed" if a and l else "arabic" if a else "latin" if l else "other"


def text_columns(df):
    t = df.text.map(clean)
    toks = t.str.split()
    sc = toks.map(lambda ws: [_script(w) for w in ws])
    return df.assign(words=toks.map(len), ar_words=sc.map(lambda s: s.count("arabic")), lat_words=sc.map(lambda s: s.count("latin")),
                     mixed_words=sc.map(lambda s: s.count("mixed")), _toks=toks)


def block(d):
    if d.empty:
        return dict(clips=0)
    w = int(d.words.sum())
    return dict(clips=len(d), hours=round(d.duration.sum() / 3600, 3), sec_mean=round(d.duration.mean(), 2),
                sec_median=round(d.duration.median(), 2), sec_max=round(d.duration.max(), 2),
                groups=int(d.group_key.nunique()), words=w, words_per_clip=round(d.words.mean(), 2),
                distinct_words=len(set(x for ws in d._toks for x in ws)),
                arabic_words=int(d.ar_words.sum()), latin_words=int(d.lat_words.sum()), mixed_script_words=int(d.mixed_words.sum()),
                latin_word_share=round(d.lat_words.sum() / max(w, 1), 4),
                clips_both_scripts=int(((d.ar_words > 0) & (d.lat_words > 0)).sum()), clips_no_latin=int((d.lat_words == 0).sum()))


def stats(df, by=("domain", "source", "channel", "group_key")):
    """{'all': {...}, 'by_part': {part: {...}}, 'by_<col>': {value: {part: {...}}}} and a flat table."""
    df = text_columns(df)
    out = {"all": block(df), "by_part": {p: block(g) for p, g in df.groupby("part")}}
    rows = [dict(column="all", value="all", part="all", **out["all"])] + [dict(column="part", value=p, part=p, **v) for p, v in out["by_part"].items()]
    for c in by:
        out[f"by_{c}"] = {}
        for v, g in df.groupby(c):
            out[f"by_{c}"][v] = {"all": block(g), **{p: block(h) for p, h in g.groupby("part")}}
            rows += [dict(column=c, value=v, part=p, **b) for p, b in out[f"by_{c}"][v].items()]
    return out, pd.DataFrame(rows)


def corpus_stats(corpus):
    d = corpus_dir(corpus)
    df = load_split(corpus, ["train", "val", "test"])
    out, table = stats(df)
    out = dict(corpus=corpus, split_sha256=sha256(d / "split.csv"), **out)
    if (d / "changed_clips.csv").exists():                       # harmonised corpus
        ch = pd.read_csv(d / "changed_clips.csv", keep_default_na=False)
        out["harmonisation"] = dict(clips_changed=len(ch), by_part=ch.part.value_counts().to_dict(),
                                    by_source_part=ch.groupby(["source", "part"]).size().rename("n").reset_index().to_dict("records"))
        if (d / "harmonize_report.json").exists():
            out["harmonisation"]["report"] = json.loads((d / "harmonize_report.json").read_text())
    (d / "data_stats.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=_np))
    table.to_csv(d / "data_stats.csv", index=False)
    return out, table


def run_stats(train, val, out_dir):
    """Stats and clip lists of the exact data a run used (called by 03_train.py)."""
    df = pd.concat([train.assign(part="train"), val.assign(part="val")])
    out, table = stats(df)
    (out_dir / "data_stats.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=_np))
    table.to_csv(out_dir / "data_stats.csv", index=False)
    cols = [c for c in ("id", "audio", "source", "domain", "channel", "group_key", "duration", "md5") if c in train]
    train[cols].to_csv(out_dir / "train_clips.csv", index=False); val[cols].to_csv(out_dir / "val_clips.csv", index=False)
    return out


def _np(x):
    return x.item() if isinstance(x, np.generic) else str(x)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    a = ap.parse_args()
    o, t = corpus_stats(a.corpus)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(t[t.column.isin(["all", "part", "domain"])].to_string(index=False))
    print("written", corpus_dir(a.corpus) / "data_stats.json")
