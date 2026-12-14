"""qwen_worker.py: transcribes clips with a Qwen3-ASR model (MoulSot) in its own environment.

Qwen3-ASR needs the `qwen_asr` package and its own torch / transformers versions, which would break the
training environment (.venv). 04_evaluate.py calls this script with .venv-qwen when `qwen_asr`
is not importable:

    ../.venv-qwen/bin/python qwen_worker.py --model atlasia/moulsot.v0.3 --clips in.csv --out out.csv

in.csv: id, path (16 kHz-readable audio). out.csv: id, prediction, duration, infer_sec (crash-safe: a rerun
continues after the clips already written).
"""
import argparse, os, tempfile, time

import librosa, numpy as np, pandas as pd, soundfile as sf, torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--language", default="Arabic")
    ap.add_argument("--adapter", help="LoRA adapter trained by 03q_train_qwen.py (merged into the base model)")
    a = ap.parse_args()
    from qwen_asr import Qwen3ASRModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = Qwen3ASRModel.from_pretrained(a.model, dtype=torch.bfloat16, device_map=dev)
    if a.adapter:
        from peft import PeftModel
        model.model = PeftModel.from_pretrained(model.model, a.adapter).merge_and_unload().eval()
    clips = pd.read_csv(a.clips, keep_default_na=False)
    done = set(pd.read_csv(a.out, keep_default_na=False).id) if os.path.exists(a.out) else set()
    tmp = os.path.join(tempfile.mkdtemp(), "t.wav")
    rows = []
    for n, r in enumerate(clips.itertuples(), 1):
        if r.id in done:
            continue
        y, sr = sf.read(r.path, dtype="float32")
        y = y.mean(axis=1) if y.ndim > 1 else y
        if sr != 16000:
            y = librosa.resample(np.asarray(y), orig_sr=sr, target_sr=16000)
        sf.write(tmp, y, 16000)
        if dev == "cuda": torch.cuda.synchronize()
        t = time.time()
        out = model.transcribe(audio=tmp, language=a.language)
        if dev == "cuda": torch.cuda.synchronize()
        out = out[0] if isinstance(out, list) and out else out
        rows.append(dict(id=r.id, prediction=str(getattr(out, "text", out)), duration=len(y) / 16000, infer_sec=time.time() - t))
        if len(rows) >= 100 or n == len(clips):
            pd.DataFrame(rows).to_csv(a.out, mode="a", header=not os.path.exists(a.out), index=False); rows = []
            print(f"{n}/{len(clips)}", flush=True)
    if rows:
        pd.DataFrame(rows).to_csv(a.out, mode="a", header=not os.path.exists(a.out), index=False)


if __name__ == "__main__":
    main()
