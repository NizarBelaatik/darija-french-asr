"""Step 11: equivalence tests (TOST) for the "no detectable difference" claims. CPU only, saved predictions.

Two one-sided tests at alpha = 0.05 are equivalent to checking that the 90% paired-bootstrap interval of the WER
difference lies inside (-margin, +margin). The margin, 2 WER points, was fixed before computing these tests: it is
about twice the standard deviation between training seeds of one configuration (Q, business test: 0.95) and below
the smallest difference reported as an advantage over MoulSot-v0.3 (3.9 points). The 90% intervals are reported so
that other margins can be applied. Clip-level and speaker-balanced (business) intervals.

    python 11_equivalence.py      -> results/v7h/equivalence.json and .md
"""
import importlib.util, json, zlib
import numpy as np
import config as C
from common import results_dir, PIPELINE

spec = importlib.util.spec_from_file_location("an", PIPELINE / "05_analyze.py")
an = importlib.util.module_from_spec(spec); spec.loader.exec_module(an)
B = C.BOOTSTRAP_RESAMPLES
MARGIN = 2.0
SIZE = {82: "S1", 220: "S2", 26: "S3"}
PAIRS = ([(f"B25_seed{s}", "MoulSot-v0.3", "test", "b2b") for s in (42, 123, 2026)] +
         [(f"B50_seed{s}", "MoulSot-v0.3", "test", "b2b") for s in (42, 123, 2026)] +
         [(f"Q_seed{s}", f"E_seed{s}", "test_guard", dom) for s in (42, 123, 2026) for dom in ("b2b", "general")] +
         [(f"E_seed{s}", f"B_seed{s}", "test_guard", "b2b") for s in (42, 123, 2026)])


def rng(*k): return np.random.default_rng(zlib.crc32("|".join(map(str, k)).encode()))


def main():
    import argparse; ap = argparse.ArgumentParser(); ap.add_argument("--corpus", default="v7h"); ap.parse_args()
    out = {}; cache = {}
    for a, b, part, dom in PAIRS:
        data = cache.setdefault(part, an.load(results_dir("v7h") / part / "predictions", None))
        x, y = data[a], data[b]; assert x.id.tolist() == y.id.tolist()
        m = (x.domain == dom).values
        xe, ye, n = x.we.values[m], y.we.values[m], x.wn.values[m]
        I = rng("tost", a, b, part, dom).integers(0, len(xe), (B, len(xe)))
        boot = 100 * (xe[I].sum(1) - ye[I].sum(1)) / n[I].sum(1)
        diff = 100 * (xe.sum() - ye.sum()) / n.sum()
        lo, hi = np.percentile(boot, [5, 95])
        res = dict(diff=round(diff, 2), ci90=[round(lo, 2), round(hi, 2)], equivalent=bool(-MARGIN < lo and hi < MARGIN))
        if dom == "b2b":                                     # speaker-balanced interval
            g = x.group.values[m]; sizes = {k: int((g == k).sum()) for k in set(g)}
            idx = [np.where(np.array([SIZE[sizes[k]] for k in g]) == s)[0] for s in ("S1", "S2", "S3")]
            r = rng("tostbal", a, b, part)
            Is = [r.integers(0, len(j), (B, len(j))) for j in idx]
            w = lambda e, II: np.mean([100 * e[j][i].sum(-1) / n[j][i].sum(-1) for j, i in zip(idx, II)], axis=0)
            full = [np.arange(len(j)) for j in idx]
            bb = w(xe, Is) - w(ye, Is); lo2, hi2 = np.percentile(bb, [5, 95])
            res["balanced"] = dict(diff=round(float(w(xe, full) - w(ye, full)), 2), ci90=[round(lo2, 2), round(hi2, 2)],
                                   equivalent=bool(-MARGIN < lo2 and hi2 < MARGIN))
        out[f"{a} vs {b}|{part}|{dom}"] = res
    (results_dir("v7h") / "equivalence.json").write_text(json.dumps(dict(margin=MARGIN, tests=out), indent=1))
    md = [f"# Equivalence (TOST, margin ±{MARGIN} WER points; 90% paired bootstrap CI)", ""]
    for k, v in out.items():
        md.append(f"- {k}: {v['diff']:+.2f} [{v['ci90'][0]:+.2f}, {v['ci90'][1]:+.2f}] equivalent={v['equivalent']}"
                  + (f"; balanced {v['balanced']['diff']:+.2f} [{v['balanced']['ci90'][0]:+.2f}, {v['balanced']['ci90'][1]:+.2f}] "
                     f"equivalent={v['balanced']['equivalent']}" if "balanced" in v else ""))
    (results_dir("v7h") / "equivalence.md").write_text("\n".join(md)); print("\n".join(md))


if __name__ == "__main__":
    main()
