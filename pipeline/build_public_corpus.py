"""Rebuilds the public (DODa) part of corpora v7 and v7h, with the split and the transcripts of the article.

    python build_public_corpus.py                        (downloads DODa, writes the wav files, builds v7 and v7h)
    python build_public_corpus.py --no-audio             (tables only)
    python build_public_corpus.py --compare v7h_check    (compares a regenerated corpus with the published transcripts)

The identifiers, parts and transcripts come from data/doda/doda_split.csv. Corpora that already exist are not replaced.
"""
import argparse, datetime, hashlib, json

import pandas as pd

import config as C
from common import DATA_DIR, clean, corpus_dir, die, load_split, sha256

PUBLIC = DATA_DIR / "doda" / "doda_split.csv"
CORPUS_COLS = ["id", "audio", "text", "source", "domain", "channel", "group_key", "duration", "md5"]


def table(pub, text_column):
    group = ["doda:" + hashlib.md5(clean(t).encode()).hexdigest() for t in pub.text_original]
    return pd.DataFrame(dict(id=pub.clip_id, audio=[f"processed/doda/d{i:05d}.wav" for i in pub.doda_index], text=pub[text_column],
                             source="doda", domain="general", channel="general", group_key=group, duration=pub.duration,
                             md5=pub.md5, group=group, part=pub.part))


def write_audio(pub):
    """16 kHz mono wav files, written once. Returns the number of files that differ from the published hashes."""
    import numpy as np
    import soundfile as sf
    out = DATA_DIR / "processed" / "doda"; out.mkdir(parents=True, exist_ok=True)
    missing = [i for i in pub.doda_index if not (out / f"d{i:05d}.wav").exists()]
    if missing:
        from datasets import Audio, load_dataset
        print(f"writing {len(missing)} wav files")
        ds = load_dataset("atlasia/DODa-audio-dataset", split="train", revision=C.DODA_REVISION).select_columns(["audio"])
        ds = ds.cast_column("audio", Audio(sampling_rate=16000))
        for i in missing:
            sf.write(out / f"d{i:05d}.wav", np.asarray(ds[i]["audio"]["array"]), 16000)
    return sum(hashlib.md5((out / f"d{i:05d}.wav").read_bytes()).hexdigest() != m for i, m in zip(pub.doda_index, pub.md5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-audio", action="store_true", help="do not download the audio")
    ap.add_argument("--compare", metavar="CORPUS", help="compare this corpus with the published harmonised transcripts")
    a = ap.parse_args()
    pub = pd.read_csv(PUBLIC, keep_default_na=False)

    if a.compare:
        new = load_split(a.compare, ["train", "val", "test"]).set_index("id")
        if set(new.index) != set(pub.clip_id):
            die(f"{a.compare} does not have the same clips")
        new = new.loc[pub.clip_id]
        texts, parts = (new.text.values != pub.text_harmonised.values).sum(), (new.part.values != pub.part.values).sum()
        print(f"{len(pub)} clips compared: {texts} different transcripts, {parts} different parts")
        raise SystemExit(int(texts + parts > 0))

    for name, column in (("v7", "text_original"), ("v7h", "text_harmonised")):
        d = corpus_dir(name)
        if (d / "split.lock.json").exists():
            print(f"{name}: already built"); continue
        d.mkdir(parents=True, exist_ok=True)
        t = table(pub, column)
        t[CORPUS_COLS].to_csv(d / "corpus.csv", index=False)
        t.to_csv(d / "split.csv", index=False)
        (d / "split.lock.json").write_text(json.dumps(dict(
            split_sha256=sha256(d / "split.csv"), corpus_sha256=sha256(d / "corpus.csv"),
            created=datetime.datetime.now().isoformat(timespec="seconds"), seed=C.SPLIT_SEED, forced_reason=None,
            note="public DODa part of the corpus"), indent=2))
        if name == "v7h":
            ch = t.assign(original_text=pub.text_original.values)
            ch[ch.text != ch.original_text][["id", "source", "part", "original_text", "text"]].to_csv(d / "changed_clips.csv", index=False)
        print(f"{name}: {t.part.value_counts().to_dict()}")

    if not a.no_audio:
        bad = write_audio(pub)
        print("audio ready" + (f" ({bad} files differ from the published hashes, check the audio library versions)" if bad else ", all hashes match"))


if __name__ == "__main__":
    main()
