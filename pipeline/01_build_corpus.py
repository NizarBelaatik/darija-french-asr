"""Step 1: every validated clip from every source goes into one table, corpus.csv.

Output columns: id, audio, text, duration, source, domain, channel, group_key, md5
group_key says which clips must stay together in the split (same speaker / agent / video / file).
"""
import argparse, hashlib, json, os, re, subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
import soundfile as sf
import config as C
from common import DATA_DIR, clean, corpus_dir, resolve

AR = re.compile(r"[؀-ۿ]")
LAT = re.compile(r"[a-zà-ÿ]")
ARABIZI = re.compile(r"[a-z]+[2379]+[a-z]*|[2379]+[a-z]+")   # m3ak, 7na, wa9t
RAW = DATA_DIR / "raw"


def doda():
    """DODa is written once to ordinary wav files, so all sources are read the same way."""
    import numpy as np
    from datasets import Audio, load_dataset
    out = DATA_DIR / "processed" / "doda"
    out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("atlasia/DODa-audio-dataset", split="train", revision=C.DODA_REVISION).select_columns(["audio", "darija_Arab_new"])
    texts = ds["darija_Arab_new"]
    rows = []
    missing = [i for i in range(len(ds)) if not (out / f"d{i:05d}.wav").exists()]
    if missing:
        print(f"  writing {len(missing)} DODa wav files (first run only)")
        audio = ds.cast_column("audio", Audio(sampling_rate=16000))
        for i in missing:
            sf.write(out / f"d{i:05d}.wav", np.asarray(audio[i]["audio"]["array"]), 16000)
    for i, t in enumerate(texts):
        # DODa has no speaker information: only the sentence can be kept together.
        rows.append(dict(audio=f"processed/doda/d{i:05d}.wav", text=t, source="doda", domain="general",
                         channel="general", group_key="doda:" + hashlib.md5(clean(t).encode()).hexdigest()))
    return rows


def recordings():
    rows = []
    if not (RAW / "recordings").exists():
        return rows
    for batch in sorted(p for p in (RAW / "recordings").iterdir() if p.is_dir()):
        for f in sorted(batch.glob("*.csv")):
            df = pd.read_csv(f, keep_default_na=False)
            if not {"person_id", "transcript", "audio_file"} <= set(df.columns):
                continue
            for r in df.itertuples():
                rows.append(dict(audio=f"raw/recordings/{batch.name}/audio/{r.person_id}/{r.audio_file}", text=r.transcript,
                                 source="recordings", domain="b2b", channel="recording-session",
                                 group_key="spk:" + str(r.person_id).strip().lower()))
    return rows


def elicited():
    f = DATA_DIR / "manifests" / "elicited.csv"
    if not f.exists():
        return []
    df = pd.read_csv(f, keep_default_na=False)
    return [dict(audio=r.audio, text=r.text, source="elicited", domain="b2b", channel="recording-session",
                 group_key=f"elicited:{r.speaker_id}") for r in df.itertuples()]


def call_agent(name):
    parts = name.split("_spk-")[0].split("-")
    for p in parts[1:3]:
        if re.fullmatch(r"\d{3}", p):
            return p
    return name.split("_spk-")[0]


def validator():
    f = RAW / "validator_exports" / C.VALIDATOR_EXPORT
    if not f.exists():
        return []
    df = pd.read_csv(f, low_memory=False, keep_default_na=False)
    rows = []
    for r in df[df.status == "Validated"].itertuples():
        path = r.file_path.replace("./data/vocals/", "raw/calls/").replace("./data/podcasts/", "raw/podcasts/")
        m = re.match(r"podcast_([\w-]{11})_", r.filename)
        if "/podcasts/" in r.file_path or m:
            video = m.group(1) if m else path.split("/")[2]
            rows.append(dict(audio=path, text=r.golden_transcript, source="podcasts", domain="general",
                             channel="podcast", group_key="video:" + video))
        else:
            rows.append(dict(audio=path, text=r.golden_transcript, source="calls", domain="b2b",
                             channel="telephone", group_key="agent:" + call_agent(r.filename)))
    return rows


def chunker():
    rows = []
    root = RAW / "chunker_exports"
    for meta in sorted(root.glob("**/metadata.csv")) if root.exists() else []:
        name = meta.parent.name
        df = pd.read_csv(meta, keep_default_na=False)
        for r in df[df.status == "Validated"].itertuples():
            rows.append(dict(audio=str((meta.parent / r.file_name).relative_to(DATA_DIR)), text=r.transcription,
                             source="chunker", domain=C.CHUNKER_DOMAINS.get(name, C.CHUNKER_DEFAULT_DOMAIN),
                             channel="chunker:" + name, group_key=f"file:{name}:{r.source or r.project}"))
    return rows


def readable(rel):
    """Some recordings are WebM files named .wav: convert those once, return the path to use."""
    p = resolve(rel)
    if not os.path.exists(p):
        return rel
    try:
        sf.info(p); return rel
    except Exception:
        new = str(Path("processed/converted") / Path(rel).relative_to("raw")) if rel.startswith("raw/") else rel
        out = Path(resolve(new)); out.parent.mkdir(parents=True, exist_ok=True)
        if not out.exists():
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", p, "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(out)], check=False)
        return new


def probe(rel):
    try:
        p = resolve(rel)
        return sf.info(p).duration, hashlib.md5(Path(p).read_bytes()).hexdigest()
    except Exception:
        return None, None


def problem(text, dur):
    t = clean(text)
    if not t: return "empty text"
    if pd.isna(dur): return "audio missing or unreadable"
    if dur < C.MIN_DURATION: return "too short"
    if dur > C.MAX_DURATION: return "too long"
    if any(ARABIZI.fullmatch(w) and w not in ("b2b", "b2c") for w in t.split()): return "arabizi (Darija in Latin letters)"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=C.CORPUS_NAME)
    a = ap.parse_args()
    rows = []
    for fn in (doda, recordings, elicited, validator, chunker):
        got = fn(); rows += got; print(f"{fn.__name__:12s} {len(got):7d} rows")
    df = pd.DataFrame(rows)
    with ThreadPoolExecutor(16) as ex:
        df["audio"] = list(ex.map(readable, df.audio))
        res = list(ex.map(probe, df.audio))
    df["duration"], df["md5"] = zip(*res)
    df["problem"] = [problem(t, d) for t, d in zip(df.text, df.duration)]
    dropped = Counter(zip(df.source, df.problem.fillna("ok")))
    bad = df[df.problem.notna()]
    df = df[df.problem.isna()].drop(columns="problem")
    before = len(df)
    df = df.drop_duplicates("md5", keep="last")                     # later batches win
    # A recording saved in two batches has the same file name; prefer the original wav over a conversion.
    df["_name"] = df.audio.map(os.path.basename); df["_conv"] = df.audio.str.startswith("processed/converted/")
    rec = df.source == "recordings"
    df = pd.concat([df[~rec], df[rec].sort_values("_conv").drop_duplicates("_name", keep="first")]).drop(columns=["_name", "_conv"])
    df = df.sort_values("audio").reset_index(drop=True)
    df.insert(0, "id", [f"c{i:06d}" for i in range(len(df))])

    d = corpus_dir(a.corpus); d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / "corpus.csv", index=False)
    bad[["audio", "text", "source", "problem"]].to_csv(d / "dropped_clips.csv", index=False)
    mixed = [(i, w) for i, t in zip(df.id, df.text) for w in clean(t).split() if AR.search(w) and LAT.search(w)]
    pd.DataFrame(mixed, columns=["id", "token"]).to_csv(d / "mixed_script_tokens.csv", index=False)
    report = dict(
        clips=len(df), hours=round(df.duration.sum() / 3600, 2), duplicates_removed=before - len(df),
        by_source={s: dict(clips=int(len(g)), hours=round(g.duration.sum() / 3600, 2), groups=int(g.group_key.nunique()))
                   for s, g in df.groupby("source")},
        dropped={f"{s} | {p}": n for (s, p), n in dropped.items() if p != "ok"},
        tokens_mixing_arabic_and_latin=len(mixed),
    )
    (d / "build_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
