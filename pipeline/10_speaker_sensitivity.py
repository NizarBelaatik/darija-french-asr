"""Step 10: speaker-level sensitivity of the business (B2B) test results. CPU only, reads saved predictions.

The business test set has 328 clips from three speakers (82 / 220 / 26 clips). The clip-level bootstrap of
09_article_numbers.py treats clips as independent; here every comparison with MoulSot-v0.3 is repeated so that the
speaker structure is respected:

  per_speaker   paired clip bootstrap within each speaker
  loso          leave one speaker out: paired clip bootstrap on the other two speakers
  balanced      speaker-balanced WER (each speaker weighs 1/3), clips resampled within each speaker
  two_level     two-level bootstrap: speakers resampled with replacement, then clips within each drawn speaker

Speakers are written as S1-S3 only (S1 = telephone calls, S2 = prompted recordings, S3 = recording session),
identified by their clip counts, so no speaker key ever reaches the outputs.

    python 10_speaker_sensitivity.py      -> results/v7h/speaker_sensitivity.json and .md
"""
import importlib.util, json, zlib

import numpy as np

import config as C
from common import results_dir, PIPELINE

spec = importlib.util.spec_from_file_location("an", PIPELINE / "05_analyze.py")
an = importlib.util.module_from_spec(spec); spec.loader.exec_module(an)

B = C.BOOTSTRAP_RESAMPLES
REF = "MoulSot-v0.3"
OURS = [f"{r}_seed{s}" for r in ("B", "E", "Q", "B50", "B25") for s in (42, 123, 2026)]
SPEAKER_BY_SIZE = {82: "S1", 220: "S2", 26: "S3"}


def rng(*key):
    return np.random.default_rng(zlib.crc32("|".join(map(str, key)).encode()))


def pv(s):
    return max(min(1.0, 2 * min((s <= 0).mean(), (s >= 0).mean())), 2 / B)


def summary(point, boot):
    return dict(diff=round(float(point), 2), lo=round(float(np.percentile(boot, 2.5)), 2),
                hi=round(float(np.percentile(boot, 97.5)), 2), p=round(float(pv(boot)), 4))


def paired(xe, ye, n, key):
    I = rng(*key).integers(0, len(xe), (B, len(xe)))
    return summary(100 * (xe.sum() - ye.sum()) / n.sum(), 100 * (xe[I].sum(1) - ye[I].sum(1)) / n[I].sum(1))


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--corpus", default="v7h"); ap.parse_args()
    out = {}
    for part in ("test", "test_guard"):
        data = an.load(results_dir("v7h") / part / "predictions", None)
        ref = data[REF]; m = (ref.domain == "b2b").values
        groups = ref.group.values[m]
        sizes = {g: int((groups == g).sum()) for g in set(groups)}
        assert sorted(sizes.values()) == sorted(SPEAKER_BY_SIZE), sizes
        spk = np.array([SPEAKER_BY_SIZE[sizes[g]] for g in groups])
        names = ["S1", "S2", "S3"]
        for s in OURS:
            if s not in data:
                continue
            x = data[s]; assert x.id.tolist() == ref.id.tolist()
            xe, ye, n = x.we.values[m], ref.we.values[m], ref.wn.values[m]
            res = dict(per_speaker={}, loso={})
            for k in names:                                           # per speaker
                i = spk == k
                res["per_speaker"][k] = dict(WER=round(100 * xe[i].sum() / n[i].sum(), 2),
                                             WER_ref=round(100 * ye[i].sum() / n[i].sum(), 2),
                                             **paired(xe[i], ye[i], n[i], ("spk", part, s, k)))
            for k in names:                                           # leave one speaker out
                i = spk != k
                res["loso"][f"without {k}"] = paired(xe[i], ye[i], n[i], ("loso", part, s, k))
            idx = [np.where(spk == k)[0] for k in names]
            def wer_of(e, I):                                         # speaker-balanced WER, resampled within speakers
                return np.mean([100 * e[j][I_].sum(-1) / n[j][I_].sum(-1) for j, I_ in zip(idx, I)], axis=0)
            g = rng("bal", part, s)
            I = [g.integers(0, len(j), (B, len(j))) for j in idx]
            full = [np.arange(len(j)) for j in idx]
            res["balanced"] = summary(wer_of(xe, full) - wer_of(ye, full), wer_of(xe, I) - wer_of(ye, I))
            g = rng("two", part, s); boot = np.empty(B)                # two-level bootstrap
            pick = g.integers(0, 3, (B, 3))
            for b in range(B):
                E = Y = N = 0.0
                for k in pick[b]:
                    j = idx[k]; J = j[g.integers(0, len(j), len(j))]
                    E += xe[J].sum(); Y += ye[J].sum(); N += n[J].sum()
                boot[b] = 100 * (E - Y) / N
            res["two_level"] = summary(100 * (xe.sum() - ye.sum()) / n.sum(), boot)
            out[f"{s}|{part}"] = res
    dst = results_dir("v7h") / "speaker_sensitivity.json"
    dst.write_text(json.dumps(out, indent=1))
    md = ["# Speaker-level sensitivity, business test (vs MoulSot-v0.3)", "",
          "| run | part | S1 | S2 | S3 | without S1 | without S2 | without S3 | balanced | two-level |", "|" + "---|" * 10]
    f = lambda r: f"{r['diff']:+.2f} (p={r['p']:.3f})"
    for k, r in out.items():
        s, part = k.split("|")
        md.append(f"| {s} | {part} | " + " | ".join(f(r["per_speaker"][x]) for x in ("S1", "S2", "S3")) + " | "
                  + " | ".join(f(r["loso"][f"without {x}"]) for x in ("S1", "S2", "S3")) + f" | {f(r['balanced'])} | {f(r['two_level'])} |")
    (results_dir("v7h") / "speaker_sensitivity.md").write_text("\n".join(md))
    print("written", dst)


if __name__ == "__main__":
    main()
