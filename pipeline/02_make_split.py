"""Step 2: one split, made once, for the whole corpus.

* Clips sharing a group_key (speaker, agent, video, file) always stay on one side.
* Optional speaker_links.csv (columns key_a, key_b) merges groups known to be the same person.
* A sentence of MIN_WORDS_SENTENCE_LOCK+ words can exist on one side only: copies are removed
  from training and validation, never from test.
* The result is locked. Nothing can silently change it afterwards.
"""
import argparse, datetime, json
import numpy as np
import pandas as pd
import config as C
from common import corpus_dir, die, sentence_key, sha256


class Union:
    def __init__(self): self.p = {}
    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b): self.p[self.find(a)] = self.find(b)


def assign(groups, seed):
    """groups: Series group -> clip count, for one source. Returns dict group -> part."""
    total = int(groups.sum())
    rng = np.random.default_rng(seed)
    order = list(groups.index[rng.permutation(len(groups))])
    parts = {g: "train" for g in order}
    filled = dict(test=0, val=0)
    target = dict(test=C.TEST_FRACTION * total, val=C.VAL_FRACTION * total)
    for g in order:
        if len(order) > 1 and groups[g] > C.MAX_HELDOUT_GROUP_SHARE * total:
            continue                        # dominant group: keep it for training
        open_parts = [p for p in ("test", "val") if filled[p] < target[p]]
        if open_parts:                      # give the group to the part furthest from its target
            part = min(open_parts, key=lambda p: filled[p] / target[p])
            parts[g] = part; filled[part] += int(groups[g])
    return parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=C.CORPUS_NAME)
    ap.add_argument("--force", metavar="REASON", help="replace an existing locked split; the reason is logged")
    a = ap.parse_args()
    d = corpus_dir(a.corpus)
    if (d / "split.lock.json").exists() and not a.force:
        die("this corpus already has a locked split. Use a new --corpus name, or --force \"reason\".")

    df = pd.read_csv(d / "corpus.csv", keep_default_na=False)
    uf = Union()
    if (d / "speaker_links.csv").exists():
        for r in pd.read_csv(d / "speaker_links.csv").itertuples():
            uf.union(r.key_a, r.key_b)
    df["group"] = df.group_key.map(uf.find)
    # A merged group spanning several sources is assigned once, with its largest source.
    main_source = df.groupby("group").source.agg(lambda s: s.value_counts().index[0])
    parts = {}
    for k, (src, grp) in enumerate(sorted(df.groupby(df.group.map(main_source)), key=lambda x: x[0])):
        parts.update(assign(grp.groupby("group").size(), C.SPLIT_SEED + k))
    df["part"] = df.group.map(parts)

    # Sentence lock: test wins over validation, validation wins over training.
    df["sent"] = df.text.map(sentence_key)
    long_ = df.sent.str.split().str.len() >= C.MIN_WORDS_SENTENCE_LOCK
    test_s = set(df.sent[long_ & (df.part == "test")])
    val_s = set(df.sent[long_ & (df.part == "val")])
    removed = (long_ & df.part.isin(["train", "val"]) & df.sent.isin(test_s)) | (long_ & (df.part == "train") & df.sent.isin(val_s))
    out = df[~removed].drop(columns="sent").reset_index(drop=True)
    d.joinpath("removed_for_sentence_overlap.csv").write_text(df[removed][["id", "part", "text"]].to_csv(index=False))
    out.to_csv(d / "split.csv", index=False)

    # Independent re-check of what was just written.
    for x, y in (("train", "val"), ("train", "test"), ("val", "test")):
        if set(out.group[out.part == x]) & set(out.group[out.part == y]):
            die(f"group appears in both {x} and {y}")
    s = out.text.map(sentence_key); lng = s.str.split().str.len() >= C.MIN_WORDS_SENTENCE_LOCK
    for x, y in (("train", "val"), ("train", "test"), ("val", "test")):
        if set(s[lng & (out.part == x)]) & set(s[lng & (out.part == y)]):
            die(f"long sentence appears in both {x} and {y}")

    table = {}
    for col in ("source", "domain", "channel"):
        table[col] = {k: {p: dict(clips=int(len(q)), hours=round(q.duration.sum() / 3600, 2), groups=int(q.group.nunique()))
                          for p, q in g.groupby("part")} for k, g in out.groupby(col)}
    warn = []
    for dom, g in out.groupby("domain"):
        for p in ("val", "test"):
            n = g[g.part == p].group.nunique()
            if dom == "b2b" and n < 3:
                warn.append(f"{dom} {p}: only {n} independent group(s); add more speakers before the final run")
            if g[g.part == p].empty:
                warn.append(f"{dom} {p}: EMPTY")
    report = dict(clips=len(out), removed_for_sentence_overlap=int(removed.sum()),
                  short_sentences_shared_note=f"sentences under {C.MIN_WORDS_SENTENCE_LOCK} words may repeat across parts",
                  table=table, warnings=warn)
    (d / "split_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (d / "split.lock.json").write_text(json.dumps(dict(
        split_sha256=sha256(d / "split.csv"), corpus_sha256=sha256(d / "corpus.csv"),
        created=datetime.datetime.now().isoformat(timespec="seconds"), seed=C.SPLIT_SEED, forced_reason=a.force), indent=2))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("\nSplit locked.")


if __name__ == "__main__":
    main()
