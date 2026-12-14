"""Step 4: run systems on the validation or test part and save per-clip predictions.

    python 04_evaluate.py --part val                     (while developing)
    python 04_evaluate.py --part test --final            (once, at the end; every use is logged)
"""
import argparse, datetime, json, os, tempfile, time
import librosa, numpy as np, pandas as pd, soundfile as sf, torch
from peft import PeftModel
from tqdm.auto import tqdm
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor, WhisperForConditionalGeneration, WhisperProcessor
import config as C
from common import clean, corpus_dir, die, load_split, models_dir, resolve, results_dir

DEV = "cuda" if torch.cuda.is_available() else "cpu"
PIPELINE_DIR = __import__("pathlib").Path(__file__).resolve().parent


def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()


def local_adapter(adapter):
    """Hub adapter -> local copy whose adapter_config.json only has fields our peft knows. Adapters saved by a
    newer peft add fields (eva_config, lora_bias...) that 0.13 rejects; they are dropped only if null/False."""
    if os.path.isdir(adapter):
        return adapter
    import dataclasses, json as _json
    from huggingface_hub import snapshot_download
    from peft import LoraConfig
    src = snapshot_download(adapter, allow_patterns=["adapter_*"])
    dst = os.path.join(PIPELINE_DIR, ".cache", "adapters", adapter.replace("/", "--"))
    os.makedirs(dst, exist_ok=True)
    cfg = _json.load(open(os.path.join(src, "adapter_config.json")))
    known = {f.name for f in dataclasses.fields(LoraConfig)}
    extra = {k: v for k, v in cfg.items() if k not in known}
    if any(v not in (None, False) for v in extra.values()):
        die(f"{adapter}: adapter uses {extra}, which peft {__import__('peft').__version__} cannot load")
    _json.dump({k: v for k, v in cfg.items() if k in known}, open(os.path.join(dst, "adapter_config.json"), "w"), indent=1)
    w = os.path.join(dst, "adapter_model.safetensors")
    if not os.path.exists(w):
        os.symlink(os.path.join(src, "adapter_model.safetensors"), w)
    return dst


def whisper(hf_id, adapter):
    proc = WhisperProcessor.from_pretrained(hf_id)
    model = WhisperForConditionalGeneration.from_pretrained(hf_id, torch_dtype=torch.bfloat16)
    if adapter:
        model = PeftModel.from_pretrained(model, local_adapter(adapter)).merge_and_unload()
    model.to(DEV).eval()
    def infer(y):
        x = proc.feature_extractor(y, sampling_rate=16000, return_tensors="pt").input_features.to(DEV).to(torch.bfloat16)
        sync(); t = time.time()
        with torch.no_grad():
            ids = model.generate(x, max_new_tokens=225, num_beams=1)
        sync()
        return proc.tokenizer.decode(ids[0], skip_special_tokens=True), time.time() - t
    return infer, model


def wav2vec(hf_id, revision=None):
    proc = Wav2Vec2Processor.from_pretrained(hf_id)
    model = Wav2Vec2ForCTC.from_pretrained(hf_id, revision=revision, use_safetensors=bool(revision)).to(DEV).eval()
    def infer(y):
        x = proc(y, sampling_rate=16000, return_tensors="pt", padding=True).input_values.to(DEV)
        sync(); t = time.time()
        with torch.no_grad():
            ids = torch.argmax(model(x).logits, dim=-1)
        sync()
        return proc.batch_decode(ids)[0], time.time() - t
    return infer, model


def qwen(hf_id):
    from qwen_asr import Qwen3ASRModel
    model = Qwen3ASRModel.from_pretrained(hf_id, dtype="bfloat16", device_map=DEV)
    tmp = os.path.join(tempfile.mkdtemp(), "t.wav")
    def infer(y):
        sf.write(tmp, y, 16000)
        sync(); t = time.time()
        r = model.transcribe(audio=tmp, language="Arabic")
        sync()
        r = r[0] if isinstance(r, list) and r else r
        return str(getattr(r, "text", r)), time.time() - t
    return infer, model


def load(sysd):
    if sysd["backend"] == "whisper": return whisper(sysd["hf_id"], sysd.get("adapter"))
    if sysd["backend"] == "wav2vec2": return wav2vec(sysd["hf_id"], sysd.get("revision"))
    if sysd["backend"] == "qwen_asr": return qwen(sysd["hf_id"])
    die("unknown backend " + sysd["backend"])


def _has_qwen():
    try:
        import qwen_asr  # noqa: F401
        return True
    except ImportError:
        return False


def external_qwen(s, df, path):
    """Qwen3-ASR (MoulSot) in its own environment .venv-qwen (see qwen_worker.py)."""
    import subprocess
    py = PIPELINE_DIR.parent / ".venv-qwen" / "bin" / "python"
    if not py.exists():
        raise RuntimeError(".venv-qwen not found: python -m venv .venv-qwen && .venv-qwen/bin/pip install qwen-asr soundfile librosa pandas")
    work = path.with_suffix(".worker")
    work.mkdir(exist_ok=True)
    pd.DataFrame(dict(id=df.id, path=[resolve(x) for x in df.audio])).to_csv(work / "clips.csv", index=False)
    if DEV == "cuda":
        torch.cuda.empty_cache()
    subprocess.run([str(py), "-u", str(PIPELINE_DIR / "qwen_worker.py"), "--model", s["hf_id"], "--clips", str(work / "clips.csv"),
                    "--out", str(work / "out.csv"), *(["--adapter", s["adapter"]] if s.get("adapter") else [])], check=True)
    o = pd.read_csv(work / "out.csv", keep_default_na=False).drop_duplicates("id").set_index("id")
    rows = [dict(id=r.id, source=r.source, domain=r.domain, channel=r.channel, group=r.group, reference=clean(r.text),
                 prediction=clean(o.prediction.get(r.id, "")), duration=o.duration.get(r.id, r.duration), infer_sec=o.infer_sec.get(r.id, 0.0))
            for r in df.itertuples()]
    if not set(df.id) <= set(o.index):
        raise RuntimeError(f"{len(set(df.id) - set(o.index))} clips missing from {work / 'out.csv'}")
    pd.DataFrame(rows).to_csv(path, index=False)
    print("done:", s["name"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["val", "test"], default="val")
    ap.add_argument("--final", action="store_true", help="required to touch the test set")
    ap.add_argument("--corpus", default=C.CORPUS_NAME)
    ap.add_argument("--tag", help="results folder name (default: the part name)")
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--only-baselines", action="store_true", help="public models only (our models are scored elsewhere)")
    ap.add_argument("--systems", nargs="+", help="only these system names")
    ap.add_argument("--smoke", action="store_true", help="8 clips per domain")
    a = ap.parse_args()
    if a.part == "test" and not a.final:
        die("the test set is scored once, at the end. Add --final if this is that moment.")

    df = load_split(a.corpus, [a.part])
    if a.smoke:
        df = df.groupby("domain").head(8).reset_index(drop=True)
    systems = []
    for d in sorted(p for p in models_dir(a.corpus).glob("*_seed*") if (p / "final").is_dir()):
        if d.name.endswith("_SMOKE") and not a.smoke:
            continue
        run = C.RUNS.get(d.name.split("_seed")[0], {})
        if run.get("backend") == "qwen_asr":
            systems.append(dict(name=d.name.replace("_SMOKE", ""), hf_id=run["base_model"], adapter=str(d / "final"), backend="qwen_asr"))
        else:
            systems.append(dict(name=d.name.replace("_SMOKE", ""), hf_id=C.BASE_MODEL, adapter=str(d / "final"), backend="whisper"))
    if a.only_baselines:
        systems = []
    if not a.no_baselines:
        systems += C.BASELINES
    if not systems:
        die("no trained run found in " + str(models_dir(a.corpus)))
    if a.systems:
        systems = [s for s in systems if s["name"] in a.systems]
        if not systems:
            die(f"none of {a.systems} is a known system")

    out = results_dir(a.corpus) / (a.tag or a.part)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    if a.part == "test":
        with open(corpus_dir(a.corpus) / "test_access_log.jsonl", "a") as f:
            f.write(json.dumps(dict(time=datetime.datetime.now().isoformat(timespec="seconds"), systems=[s["name"] for s in systems], tag=a.tag)) + "\n")

    failures = {}
    for s in systems:
        path = out / "predictions" / f"{s['name']}.csv"
        if path.exists():
            print("already done:", s["name"]); continue
        partial = out / "predictions" / f"{s['name']}.partial.csv"
        rows = pd.read_csv(partial, keep_default_na=False).to_dict("records") if partial.exists() else []
        done = {r["id"] for r in rows}
        if s["backend"] == "qwen_asr" and not _has_qwen():
            try:
                external_qwen(s, df, path)
            except Exception as e:
                failures[s["name"]] = repr(e); print("FAILED", s["name"], e)
            continue
        try:
            infer, model = load(s)
        except Exception as e:
            failures[s["name"]] = repr(e); print("FAILED to load", s["name"], e); continue
        for k, r in enumerate(tqdm(df.itertuples(), total=len(df), desc=s["name"], mininterval=10)):
            if r.id in done:
                continue
            ref = clean(r.text)
            y, sr = sf.read(resolve(r.audio), dtype="float32")
            y = y.mean(axis=1) if y.ndim > 1 else y
            if sr != 16000:
                y = librosa.resample(np.asarray(y), orig_sr=sr, target_sr=16000)
            hyp, t = infer(y)
            rows.append(dict(id=r.id, source=r.source, domain=r.domain, channel=r.channel, group=r.group,
                             reference=ref, prediction=clean(hyp), duration=len(y) / 16000, infer_sec=t))
            if len(rows) % 200 == 0:          # crash-safe: a restart continues from here
                pd.DataFrame(rows).to_csv(partial, index=False)
        pd.DataFrame(rows).to_csv(path, index=False)
        partial.unlink(missing_ok=True)
        del model, infer
        if DEV == "cuda":
            torch.cuda.empty_cache()
    (out / "failures.json").write_text(json.dumps(failures, indent=2))
    print("Predictions in", out)


if __name__ == "__main__":
    main()
