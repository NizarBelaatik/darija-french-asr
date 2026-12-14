"""Step 6: our models vs the public Darija ASR systems, on the same clips and the same references.

    python 06_compare_systems.py --corpus v7h --part val                 (while developing)
    python 06_compare_systems.py --corpus v7h --part test --final        (once, at the end; logged)
    python 06_compare_systems.py --corpus v7h --part val --systems MoulSot-v0.3 whisper-large-v3-turbo

1. 04_evaluate.py scores every public system in config.BASELINES (and our trained models, if not done yet).
   Finished systems are skipped, so an interrupted run continues. MoulSot runs in .venv-qwen.
2. 05_analyze.py writes the usual tables (WER with CI, script-aware LER / SER, paired tests, latency...).
3. This script joins them with what each system was trained on (config.SYSTEM_INFO) into
   results/<corpus>/<part>/table_systems.csv and SYSTEMS.md: accuracy against the amount of labelled
   Darija speech, the "less data" argument of the paper.

References are the corpus' own (v7h = French in Latin script, the convention MoulSot also follows).
Script-aware LER counts a French word written in Arabic letters as recognised, so systems with another
convention are not penalised for the script alone.
"""
import argparse, json, subprocess, sys

import pandas as pd

import config as C
from common import models_dir, results_dir, PIPELINE


def sh(*args):
    print("$", " ".join(map(str, args)), flush=True)
    subprocess.run([sys.executable, "-u", *map(str, args)], cwd=PIPELINE, check=True)


def our_info(corpus):
    rows = {}
    for f in sorted(models_dir(corpus).glob("*_seed*/run_info.json")):
        i = json.loads(f.read_text())
        hours = i.get("train_hours_audio")
        if hours is None:                                    # runs trained before run_info had hours
            st = f.parent / "data_stats.json"
            hours = json.loads(st.read_text())["by_part"]["train"]["hours"] if st.exists() else None
        rows[f.parent.name] = dict(base=i.get("base_model", C.OUR_SYSTEM_INFO["base"]).split("/")[-1], params_m=round(i.get("trainable_params_exact", i.get("trainable_params", 0)) / 1e6, 1),
                                   darija_hours=hours, labels=C.OUR_SYSTEM_INFO["labels"], french_script=C.OUR_SYSTEM_INFO["french_script"],
                                   data=f"{C.OUR_SYSTEM_INFO['data']}: {i['label']}", source="this work")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=C.CORPUS_NAME)
    ap.add_argument("--part", choices=["val", "test"], default="val")
    ap.add_argument("--final", action="store_true", help="required for the test set")
    ap.add_argument("--systems", nargs="+", help="only these public systems (default: all of config.BASELINES)")
    ap.add_argument("--skip-eval", action="store_true", help="only rebuild the tables from saved predictions")
    ap.add_argument("--tag", help="results folder name (default: the part name)")
    ap.add_argument("--smoke", action="store_true", help="8 clips per domain, with --tag, to check the script")
    a = ap.parse_args()
    if a.part == "test" and not a.final:
        sys.exit("ERROR: the test set is scored once, at the end. Add --final if this is that moment.")

    if not a.skip_eval:
        fin = ["--final"] if a.part == "test" else []
        sel = ["--only-baselines", "--systems", *a.systems] if a.systems else []
        if a.smoke and not a.tag:
            sys.exit("ERROR: --smoke needs --tag, so the real results folder is not touched")
        opt = (["--tag", a.tag] if a.tag else []) + (["--smoke"] if a.smoke else [])
        sh("04_evaluate.py", "--corpus", a.corpus, "--part", a.part, *fin, *sel, *opt)
        sh("05_analyze.py", "--corpus", a.corpus, "--part", a.tag or a.part)

    out = results_dir(a.corpus) / (a.tag or a.part)
    wer = pd.read_csv(out / "table_wer.csv")
    sa = pd.read_csv(out / "table_script_aware.csv")
    info = {**C.SYSTEM_INFO, **our_info(a.corpus)}
    rows = []
    for s in sorted(wer.system.unique()):
        r = dict(system=s)
        for dom in ("b2b", "general"):
            w = wer[(wer.system == s) & (wer.scope == "domain") & (wer.value == dom)]
            q = sa[(sa.system == s) & (sa.domain == dom)]
            if len(w):
                w = w.iloc[0]
                r.update({f"{dom}_WER": w.WER, f"{dom}_CI": f"{w.lo:.1f}-{w.hi:.1f}", f"{dom}_CER": w.CER})
            if len(q):
                q = q.iloc[0]
                r.update({f"{dom}_LER": q.all_LER, f"{dom}_SER": q.all_SER, f"{dom}_french_SER": q.french_SER})
        allw = wer[(wer.system == s) & (wer.scope == "all")]
        r["RTF"] = allw.RTF.iloc[0] if len(allw) else None
        r.update(info.get(s, dict(darija_hours=None, labels="?", source="?")))
        rows.append(r)
    t = pd.DataFrame(rows)
    first = ["system", "darija_hours", "b2b_WER", "b2b_CI", "b2b_LER", "b2b_SER", "general_WER", "general_CI", "general_LER",
             "general_SER", "RTF", "base", "params_m", "labels", "french_script", "data", "source"]
    t = t[[c for c in first if c in t] + [c for c in t if c not in first]].sort_values("b2b_WER" if "b2b_WER" in t else "system")
    t.round(3).to_csv(out / "table_systems.csv", index=False)

    # Seeds pooled for our runs: mean and sd, the numbers to quote
    ours = t[t.system.str.contains(r"_seed\d+$")].copy()
    if len(ours):
        ours["run"] = ours.system.str.replace(r"_seed\d+$", "", regex=True)
        agg = ours.groupby("run").agg(seeds=("system", "size"), darija_hours=("darija_hours", "first"),
                                      b2b_WER=("b2b_WER", "mean"), b2b_sd=("b2b_WER", "std"),
                                      general_WER=("general_WER", "mean"), general_sd=("general_WER", "std"))
        agg.round(2).to_csv(out / "table_systems_ours_by_run.csv")

    fmt = lambda v, d=1: "–" if v is None or pd.isna(v) else f"{v:.{d}f}"
    lines = [f"# Systems compared: {a.part} ({a.corpus})", "",
             "Same clips, same references (French in Latin script). LER = recognition errors only; SER = script errors among",
             "recognised words. Darija hours = labelled Darija speech used for fine-tuning (not the base model's pre-training).", "",
             "| System | Darija h | B2B WER (95% CI) | B2B LER | B2B SER | General WER | General LER | RTF | Labels |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        lines.append(f"| {r.system} | {fmt(r.darija_hours, 1) if r.darija_hours not in (None, '') else '–'} | {fmt(getattr(r, 'b2b_WER', None))} "
                     f"({getattr(r, 'b2b_CI', '–')}) | {fmt(getattr(r, 'b2b_LER', None))} | {fmt(getattr(r, 'b2b_SER', None))} | "
                     f"{fmt(getattr(r, 'general_WER', None))} | {fmt(getattr(r, 'general_LER', None))} | {fmt(r.RTF, 3)} | {r.labels} |")
    lines += ["", "Sources: " + "; ".join(sorted({str(v) for v in t.source if str(v).startswith("http")}))]
    (out / "SYSTEMS.md").write_text("\n".join(lines))
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(t[[c for c in first[:11] if c in t]].round(2).to_string(index=False))
    print("\nwritten", out / "table_systems.csv", "and", out / "SYSTEMS.md")


if __name__ == "__main__":
    main()
