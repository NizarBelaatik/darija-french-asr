"""Step 3: train one run. Reads train and validation only; the test set is never loaded here.

    python 03_train.py --run E --seed 42

Safe to stop at any time: rerunning the same command resumes from the last complete checkpoint.
Creating the file PAUSE in the run folder saves a checkpoint at the next step and exits (code 3).
Live progress is written to progress.json in the run folder.
"""
import argparse, datetime, json, math, os, platform, sys, time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import evaluate, numpy as np, pandas as pd, torch
from datasets import Audio, Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments, TrainerCallback, WhisperFeatureExtractor,
                          WhisperForConditionalGeneration, WhisperProcessor, WhisperTokenizer, set_seed)
import transformers.trainer, transformers.trainer_utils
import config as C
from common import clean, corpus_dir, die, load_split, models_dir, normalize, resolve

PAUSED_EXIT = 3

# transformers 5.x refuses torch.load (optimizer.pt, scheduler.pt, rng_state.pth) below torch 2.6, because
# of CVE-2025-32434: a malicious checkpoint file could run code. The only files loaded here are the
# checkpoints this script wrote itself, and every run stays on the same torch (2.5.1) for a fair comparison.
transformers.trainer.check_torch_load_is_safe = transformers.trainer_utils.check_torch_load_is_safe = lambda: None
# Loading stays weights_only=True. rng_state.pth also holds numpy's RNG state, which torch 2.5 does not allow
# by default; allow exactly the types it contains (checked in the A, C and D checkpoints), nothing more.
import _codecs
torch.serialization.add_safe_globals([np._core.multiarray._reconstruct, np.ndarray, np.dtype, np.dtypes.UInt32DType, _codecs.encode])


class Trainer(Seq2SeqTrainer):
    """Seq2SeqTrainer whose validation uses its own number of data workers (see eval_num_workers in config)."""

    def __init__(self, *a, eval_num_workers=0, **kw):
        super().__init__(*a, **kw); self.eval_num_workers = eval_num_workers

    def get_eval_dataloader(self, eval_dataset=None):
        n = self.args.dataloader_num_workers
        self.args.dataloader_num_workers = self.eval_num_workers
        try:
            return super().get_eval_dataloader(eval_dataset)
        finally:
            self.args.dataloader_num_workers = n


def latest_complete_checkpoint(out_dir):
    """Newest checkpoint with every file needed to resume (a crash while saving leaves an incomplete one)."""
    cks = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]), reverse=True)
    for c in cks:
        if all((c / f).exists() for f in ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth")) \
                and (c / "adapter_model.safetensors").exists():
            return str(c)
    return None


class Progress(TrainerCallback):
    """Writes progress.json (step, losses, validation history, timing) and handles the PAUSE file."""

    def __init__(self, out_dir, info, eval_batches, patience=None):
        self.out_dir, self.file, self.pause = out_dir, out_dir / "progress.json", out_dir / "PAUSE"
        self.info, self.eval_batches, self.patience = info, eval_batches, patience
        self.paused, self.last_write, self.eval_start = False, 0.0, None
        old = json.loads(self.file.read_text()) if self.file.exists() else {}
        self.p = dict(info, phase="loading", step=0, max_steps=None, eval_done=0, eval_total=eval_batches,
                      losses=[], evals=[], best=None, checkpoint=None,
                      train_seconds=old.get("train_seconds", 0.0), eval_seconds=old.get("eval_seconds", 0.0),
                      evals_timed=old.get("evals_timed", 0), steps_timed=old.get("steps_timed", 0), pid=os.getpid())
        self.t_step = None

    def write(self, force=False):
        now = time.time()
        if force or now - self.last_write > 1.0:
            self.p["updated"] = datetime.datetime.now().isoformat(timespec="seconds")
            tmp = self.file.with_suffix(".tmp"); tmp.write_text(json.dumps(self.p, indent=1)); tmp.replace(self.file)
            self.last_write = now

    def _history(self, logs, step):
        if "loss" in logs:
            self.p["losses"].append([step, float(logs["loss"])])
        if "eval_selection_wer" in logs:
            e = {"step": step, **{k[5:]: float(v) for k, v in logs.items() if k.startswith("eval_wer") or k == "eval_selection_wer"}}
            self.p["evals"].append(e)
            if self.p["best"] is None or e["selection_wer"] < self.p["best"]["selection_wer"]:
                self.p["best"] = e

    def on_train_begin(self, args, state, control, **kw):
        self.p["max_steps"], self.p["step"] = state.max_steps, state.global_step
        for logs in state.log_history:              # restored from the checkpoint when resuming
            self._history(logs, logs.get("step", 0))
        self.p["phase"] = "training"; self.t_step = time.time(); self.write(True)

    def on_step_end(self, args, state, control, **kw):
        now = time.time()
        if self.t_step:
            self.p["train_seconds"] += now - self.t_step; self.p["steps_timed"] += 1
        self.t_step = now
        self.p["step"] = state.global_step
        if self.pause.exists() and not self.paused:
            self.paused = True; self.p["phase"] = "pausing"
            control.should_save = True; control.should_training_stop = True
        self.write()
        return control

    def on_prediction_step(self, args, state, control, **kw):
        if self.eval_start is None:
            self.eval_start = time.time(); self.p["phase"] = "validating"; self.p["eval_done"] = 0
        self.p["eval_done"] += 1; self.write()

    def on_evaluate(self, args, state, control, **kw):
        if self.eval_start is not None:
            self.p["eval_seconds"] += time.time() - self.eval_start; self.p["evals_timed"] += 1
        self.eval_start = None; self.p["phase"] = "saving"; self.write(True)

    def on_log(self, args, state, control, logs=None, **kw):
        self._history(logs or {}, state.global_step)
        # Early stopping, counted on the whole validation history (restored on resume, so a pause does not
        # reset it). The checkpoint of this step is saved, then load_best_model_at_end restores the best one.
        if self.patience and logs and "eval_selection_wer" in logs:
            steps = [e["step"] for e in self.p["evals"]]
            if len(steps) - 1 - steps.index(self.p["best"]["step"]) >= self.patience:
                self.p["early_stopped"] = state.global_step; control.should_training_stop = True
                print(f"Early stop at step {state.global_step}: {self.patience} validation checks without improvement "
                      f"(best step {self.p['best']['step']})", flush=True)
        self.write(True)
        return control

    def on_save(self, args, state, control, **kw):
        self.p["checkpoint"] = f"checkpoint-{state.global_step}"
        self.p["phase"] = "pausing" if self.paused else "training"
        self.t_step = time.time(); self.write(True)


def data_fraction(train, fraction):
    """The same nested subset every time: within each source, clips ordered by a hash of their id, first `fraction`
    kept. So 25% is inside 50%, and every source keeps its share of the data."""
    import hashlib
    key = train.id.map(lambda i: hashlib.md5(f"subset|{i}".encode()).hexdigest())
    parts = [g.loc[key[g.index].sort_values().index].head(round(fraction * len(g))) for _, g in train.groupby("source")]
    return pd.concat(parts).sort_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, choices=C.RUNS)
    ap.add_argument("--seed", type=int, default=C.SEEDS[0])
    ap.add_argument("--corpus", default=C.CORPUS_NAME)
    ap.add_argument("--smoke", action="store_true", help="tiny check of the whole script, a few minutes")
    a = ap.parse_args()
    run = C.RUNS[a.run]; T = dict(C.TRAIN)
    if run.get("backend") == "qwen_asr":
        die(f"run {a.run} is a Qwen3-ASR run: use  ../.venv-qwen/bin/python 03q_train_qwen.py --run {a.run}")
    set_seed(a.seed)
    out_dir = models_dir(a.corpus) / (f"{a.run}_seed{a.seed}" + ("_SMOKE" if a.smoke else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "run_info.json").exists():
        print("This run is already finished:", out_dir); return

    df = load_split(a.corpus, ["train", "val"])
    train = df[(df.part == "train") & df.domain.isin(run["domains"])]
    val = df[(df.part == "val") & df.domain.isin(run["domains"])]
    if train.empty or val.empty:
        die(f"run {a.run}: no train or validation data for domains {run['domains']}")
    if run.get("fraction"):
        train = data_fraction(train, run["fraction"])
    if a.smoke:
        train = train.groupby("domain").head(24); val = val.groupby("domain").head(8)
        T.update(eval_steps=2, logging_steps=1, warmup_steps=0)
    train, val = train.reset_index(drop=True), val.reset_index(drop=True)
    if not (out_dir / "data_stats.json").exists():      # stats + clip lists of exactly what this run uses
        import data_stats
        data_stats.run_stats(train, val, out_dir)
    print(f"Run {a.run} ({run['label']}), seed {a.seed}: train {len(train)}, val {val.domain.value_counts().to_dict()}", flush=True)

    fe = WhisperFeatureExtractor.from_pretrained(C.BASE_MODEL)
    tok = WhisperTokenizer.from_pretrained(C.BASE_MODEL, language=None, task="transcribe")
    processor = WhisperProcessor(feature_extractor=fe, tokenizer=tok)

    def to_dataset(d):
        ds = Dataset.from_dict(dict(audio=[resolve(x) for x in d.audio], text=list(d.text)))
        return ds.cast_column("audio", Audio(sampling_rate=16000))

    def featurize(b):
        feats = fe([np.asarray(x["array"], dtype=np.float32) for x in b["audio"]], sampling_rate=16000).input_features
        return dict(input_features=list(feats), labels=[tok(normalize(t)).input_ids for t in b["text"]])

    train_ds = to_dataset(train).shuffle(seed=a.seed).with_transform(featurize)
    val_ds = to_dataset(val).with_transform(featurize)

    @dataclass
    class Collator:
        processor: Any
        def __call__(self, features):
            batch = self.processor.feature_extractor.pad([{"input_features": f["input_features"]} for f in features], return_tensors="pt")
            lab = self.processor.tokenizer.pad([{"input_ids": f["labels"]} for f in features], return_tensors="pt")
            batch["labels"] = lab["input_ids"].masked_fill(lab.attention_mask.ne(1), -100)
            return batch

    model = WhisperForConditionalGeneration.from_pretrained(C.BASE_MODEL, torch_dtype=torch.bfloat16)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(r=run["rank"], lora_alpha=C.ALPHA_OVER_RANK * run["rank"],
                                             target_modules=C.LORA_TARGETS, lora_dropout=C.LORA_DROPOUT, bias="none"))
    model.print_trainable_parameters()
    if T["gradient_checkpointing"]:
        model.gradient_checkpointing_enable()
    model.config.use_cache = False

    wer_metric = evaluate.load("wer")
    val_domains = np.array(val.domain)

    def compute_metrics(pred):
        ids, labels = pred.predictions, pred.label_ids
        labels[labels == -100] = tok.pad_token_id
        hyp = [clean(s) or " " for s in tok.batch_decode(ids, skip_special_tokens=True)]
        ref = [clean(s) for s in tok.batch_decode(labels, skip_special_tokens=True)]
        out, doms = {}, sorted(set(val_domains))
        for dom in doms:
            m = np.where(val_domains == dom)[0]
            out[f"wer_{dom}"] = wer_metric.compute(predictions=[hyp[i] for i in m], references=[ref[i] for i in m])
        # Every domain counts equally, so a large domain cannot decide alone.
        out["selection_wer"] = float(np.mean([out[f"wer_{d}"] for d in doms]))
        return out

    args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir), seed=a.seed, data_seed=a.seed,
        per_device_train_batch_size=T["batch_size"], per_device_eval_batch_size=T["eval_batch_size"],
        gradient_accumulation_steps=T["gradient_accumulation"], learning_rate=T["learning_rate"],
        lr_scheduler_type=T["lr_scheduler"], warmup_steps=T["warmup_steps"], num_train_epochs=T["num_train_epochs"],
        max_steps=4 if a.smoke else -1, gradient_checkpointing=T["gradient_checkpointing"], bf16=True,
        eval_strategy="steps", eval_steps=T["eval_steps"], save_steps=T["eval_steps"], logging_steps=T["logging_steps"],
        save_total_limit=T["save_total_limit"], remove_unused_columns=False, dataloader_num_workers=T["num_workers"],
        predict_with_generate=True, generation_max_length=225, generation_num_beams=1,
        load_best_model_at_end=True, metric_for_best_model="eval_selection_wer", greater_is_better=False,
        report_to=["tensorboard"], logging_dir=str(out_dir / "tensorboard"), disable_tqdm=True,
    )
    info = dict(run=a.run, seed=a.seed, label=run["label"], rank=run["rank"], train_clips=len(train))
    progress = Progress(out_dir, info, math.ceil(len(val) / T["eval_batch_size"]), T.get("early_stopping_patience"))
    trainer = Trainer(args=args, model=model, train_dataset=train_ds, eval_dataset=val_ds, data_collator=Collator(processor),
                      processing_class=fe, compute_metrics=compute_metrics, callbacks=[progress],
                      eval_num_workers=T.get("eval_num_workers", T["num_workers"]))
    resume = latest_complete_checkpoint(out_dir)
    print("Resuming from " + resume if resume else "Starting fresh", flush=True)
    (out_dir / "PAUSE").unlink(missing_ok=True)
    trainer.train(resume_from_checkpoint=resume)      # a crash stops here; rerun the same command to resume

    if progress.paused:
        (out_dir / "PAUSE").unlink(missing_ok=True)
        progress.p["phase"] = "paused"; progress.write(True)
        print(f"Paused at step {trainer.state.global_step}. Run again to continue.", flush=True)
        sys.exit(PAUSED_EXIT)

    final = out_dir / "final"
    model.save_pretrained(final); processor.save_pretrained(final)
    p = progress.p
    pd.DataFrame(p["evals"]).to_csv(out_dir / "validation_history.csv", index=False)
    pd.DataFrame(p["losses"], columns=["step", "loss"]).to_csv(out_dir / "loss_history.csv", index=False)
    run_info = dict(run=a.run, seed=a.seed, label=run["label"], domains=run["domains"], rank=run["rank"],
                    alpha=C.ALPHA_OVER_RANK * run["rank"], trainable_params=run["rank"] * 768000,
                    train_clips=len(train), val_clips=val.domain.value_counts().to_dict(), data_fraction=run.get("fraction", 1.0),
                    train_by_source=train.source.value_counts().to_dict(), best_checkpoint=trainer.state.best_model_checkpoint,
                    best_step=(p["best"] or {}).get("step"), best_validation=p["best"], total_steps=trainer.state.global_step,
                    max_steps=trainer.state.max_steps, early_stopped_at=p.get("early_stopped"),
                    training_config=T, training_hours=round((p["train_seconds"] + p["eval_seconds"]) / 3600, 2),
                    finished=datetime.datetime.now().isoformat(timespec="seconds"),
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", torch=torch.__version__,
                    python=platform.python_version(),
                    corpus=a.corpus, split_sha256=json.loads((corpus_dir(a.corpus) / "split.lock.json").read_text())["split_sha256"],
                    base_model=C.BASE_MODEL, lora_targets=C.LORA_TARGETS, lora_dropout=C.LORA_DROPOUT,
                    trainable_params_exact=int(sum(x.numel() for x in model.parameters() if x.requires_grad)),
                    total_params=int(sum(x.numel() for x in model.parameters())),
                    train_hours_audio=round(train.duration.sum() / 3600, 3), val_hours_audio=round(val.duration.sum() / 3600, 3),
                    train_by_domain=train.domain.value_counts().to_dict(), train_groups=int(train.group_key.nunique()),
                    peak_gpu_memory_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
                    validation_history=p["evals"])
    (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2, ensure_ascii=False))
    (out_dir / "training_log.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    p["phase"] = "done"; progress.write(True)
    try:
        import figures
        figures.learning_curves(p, out_dir / "learning_curves.png")
    except Exception as e:
        print("figure not made:", e)
    print(json.dumps(run_info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
