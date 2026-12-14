"""Step 7: repetition guard, a fixed post-processing of the transcripts, applied the same way to every system.

Whisper-type decoders sometimes loop on a clip ("et donc et donc et donc ..." until the token limit). On the
business test 1-3 such clips out of 328 add up to 12 WER points to a combined model. The guard removes the
loop, nothing else:
  1. a phrase of 1-8 words repeated MAX_REPEATS+1 times or more in a row is kept once;
  2. the transcript is cut at ceil(MAX_WPS * duration) words.

Both limits come from the TRAINING transcripts only (the most repeats in a row and the fastest speech rate
seen in real speech), so nothing is tuned on validation or test. On validation the guard is checked to change
nothing that matters; on test it is applied once, and reported as a separate "+ guard" result next to the raw one.

    python 07_repetition_guard.py --corpus v7h --part val
    python 07_repetition_guard.py --corpus v7h --part test --final

Writes results/<corpus>/<part>_guard/ (and results/<old>/<part>_guard/ for the v7 vs v7h table), the usual
tables (05_analyze) and the systems table (06_compare_systems), plus guard_report.csv: per system, how many
clips the guard changed and the WER before and after.
"""
import argparse, json, math, subprocess, sys

import pandas as pd

from common import clean, load_split, results_dir, PIPELINE

MAX_N = 8


def train_limits(corpus):
    tr = load_split(corpus, ["train"])
    words = tr.text.map(clean).str.split()
    return dict(max_repeats=int(words.map(max_run).max()), max_wps=float((words.str.len() / tr.duration).max()),
                train_clips=len(tr), corpus=corpus)


def max_run(ws):
    best = 1
    for n in range(1, MAX_N + 1):
        for i in range(len(ws) - n):
            k = 1
            while ws[i + k * n:i + (k + 1) * n] == ws[i:i + n]:
                k += 1
            best = max(best, k)
    return best


def guard(text, duration, lim):
    ws = str(text).split()
    out, i = [], 0
    while i < len(ws):
        for n in range(1, MAX_N + 1):                       # shortest repeating phrase first
            k = 1
            while ws[i + k * n:i + (k + 1) * n] == ws[i:i + n] and len(ws[i:i + n]) == n:
                k += 1
            if k > lim["max_repeats"]:
                out += ws[i:i + n]; i += k * n
                break
        else:
            out.append(ws[i]); i += 1
    cap = math.ceil(math.ceil(lim["max_wps"]) * duration)
    return " ".join(out[:max(cap, 1)])


def sh(*args):
    print("$", " ".join(map(str, args)), flush=True)
    subprocess.run([sys.executable, "-u", *map(str, args)], cwd=PIPELINE, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="v7h")
    ap.add_argument("--old", default="v7", help="older corpus whose models are also guarded (v7 vs v7h table)")
    ap.add_argument("--part", choices=["val", "test"], default="val")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    if a.part == "test" and not a.final:
        sys.exit("ERROR: the test set is scored once, at the end. Add --final if this is that moment.")

    lim = train_limits(a.corpus)
    tag = f"{a.part}_guard"
    print("limits from the training transcripts:", lim)
    report = []
    for corpus in (a.corpus, a.old):
        src = results_dir(corpus) / a.part / "predictions"
        if not src.exists():
            continue
        dst = results_dir(corpus) / tag / "predictions"; dst.mkdir(parents=True, exist_ok=True)
        (results_dir(corpus) / tag / "guard_params.json").write_text(json.dumps(lim, indent=2))
        for f in sorted(x for x in src.glob("*.csv") if not x.name.endswith(".partial.csv")):
            d = pd.read_csv(f, keep_default_na=False)
            new = [guard(p, dur, lim) for p, dur in zip(d.prediction, d.duration)]
            changed = sum(clean(x) != clean(y) for x, y in zip(d.prediction, new))
            d.assign(prediction=new).to_csv(dst / f.name, index=False)
            report.append(dict(corpus=corpus, system=f.stem, clips=len(d), clips_changed=changed))
    out = results_dir(a.corpus) / tag
    sh("05_analyze.py", "--corpus", a.corpus, "--part", tag, "--compare-old", a.old)
    sh("06_compare_systems.py", "--corpus", a.corpus, "--part", a.part, *(["--final"] if a.final else []), "--skip-eval", "--tag", tag)

    raw = pd.read_csv(results_dir(a.corpus) / a.part / "table_wer.csv"); grd = pd.read_csv(out / "table_wer.csv")
    key = ["system", "scope", "value"]
    m = raw[raw.scope.isin(["all", "domain"])][key + ["WER"]].merge(grd[key + ["WER"]], on=key, suffixes=("_raw", "_guard"))
    m["value"] = m.scope.where(m.scope == "all", m.value)
    w = m.pivot_table(index="system", columns="value", values=["WER_raw", "WER_guard"])
    w.columns = [f"{v}_{k.split('_')[1]}" for k, v in w.columns]
    rep = pd.DataFrame(report)
    rep = rep[rep.corpus == a.corpus].drop(columns="corpus").set_index("system").join(w).round(2)
    rep.to_csv(out / "guard_report.csv")
    pd.set_option("display.width", 220, "display.max_columns", 20)
    print("\nRepetition guard (limits from training data):", f"max {lim['max_repeats']} repeats in a row, {math.ceil(lim['max_wps'])} words/s")
    print(rep.to_string())
    print("\nwritten", out)


if __name__ == "__main__":
    main()
