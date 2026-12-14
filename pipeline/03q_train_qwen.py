"""Step 3 (Qwen3-ASR): train one Qwen run with LoRA. Runs in .venv-qwen (qwen_asr needs its own torch and
transformers). Same data, split, schedule, validation, early stopping and outputs as 03_train.py (Whisper),
so the two base models are compared under identical conditions.

    ../.venv-qwen/bin/python 03q_train_qwen.py --run Q --seed 42 --corpus v7h
    ../.venv-qwen/bin/python 03q_train_qwen.py --run Q --seed 42 --corpus v7h --smoke     (a few minutes)

Base model: Qwen/Qwen3-ASR-1.7B, the base of MoulSot-v0.3. LoRA (rank and alpha = 2r as in config.RUNS) on the
attention and feed-forward projections of the audio encoder and of the language model (key projection
excluded, as for Whisper). Targets are "language Arabic<asr_text>" + transcript, as in the official Qwen3-ASR
fine-tuning recipe, and inference forces the same language prefix.

Every eval_steps the model transcribes the whole validation set (greedy decoding), the per-domain WER is
computed and their mean is the selection score, exactly as for Whisper. The best adapter is kept in best/,
training stops after early_stopping_patience checks without improvement, and best/ becomes final/.
Safe to stop: rerunning resumes from the last complete checkpoint. A PAUSE file in the run folder pauses (exit 3).
"""
import argparse, datetime, json, math, os, platform, re, shutil, sys, time
from dataclasses import dataclass
from typing import Any

import jiwer, librosa, numpy as np, pandas as pd, torch
from peft import LoraConfig, get_peft_model
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

import config as C
from common import clean, corpus_dir, die, load_split, models_dir, normalize, resolve

PAUSED_EXIT = 3
LANG_PREFIX = "language Arabic<asr_text>"


def load_audio(path):
    y, _ = librosa.load(resolve(path), sr=16000, mono=True)
    return y


def patch_outer_forward(model):
    """The outer Qwen3-ASR model has no forward for training; route it to the thinker (official recipe)."""
    cls = model.__class__
    if getattr(cls, "_forward_patched", False):
        return
    def forward(self, input_ids=None, attention_mask=None, input_features=None, feature_attention_mask=None, labels=None, **kw):
        return self.thinker.forward(input_ids=input_ids, attention_mask=attention_mask, input_features=input_features,
                                    feature_attention_mask=feature_attention_mask, labels=labels, **kw)
    cls.forward = forward; cls._forward_patched = True


@dataclass
class Collator:
    processor: Any
    prefix: str

    def __call__(self, feats):
        audios = [load_audio(f["audio"]) for f in feats]
        eos = self.processor.tokenizer.eos_token or ""
        full = [self.prefix + LANG_PREFIX + normalize(f["text"]) + eos for f in feats]
        pre = [self.prefix] * len(feats)
        x = self.processor(text=full, audio=audios, return_tensors="pt", padding=True, truncation=False)
        p = self.processor(text=pre, audio=audios, return_tensors="pt", padding=True, truncation=False)
        labels = x["input_ids"].clone()
        for i, n in enumerate(p["attention_mask"].sum(1).tolist()):   # left part = prompt + audio: no loss
            labels[i, :n] = -100
        if self.processor.tokenizer.pad_token_id is not None:
            labels[labels == self.processor.tokenizer.pad_token_id] = -100
        x["labels"] = labels
        return x


class CastTrainer(Trainer):
    def _prepare_inputs(self, inputs):
        inputs = super()._prepare_inputs(inputs)
        dt = next(self.model.parameters()).dtype
        return {k: (v.to(dt) if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in inputs.items()}


def transcribe(model, processor, prompt, audios, batch=32, max_new_tokens=256, progress=None):
    """Greedy transcription of a list of waveforms, with the language prefix forced in the prompt."""
    outs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(audios), batch):
            sub = audios[i:i + batch]
            x = processor(text=[prompt + LANG_PREFIX] * len(sub), audio=sub, return_tensors="pt", padding=True)
            x = x.to(model.device)
            x = {k: (v.to(torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in x.items()}
            ids = model.generate(**x, max_new_tokens=max_new_tokens, do_sample=False)
            seq = getattr(ids, "sequences", ids)
            dec = processor.batch_decode(seq[:, x["input_ids"].shape[1]:], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            outs += [re.sub(r"^.*?<asr_text>", "", d).strip() for d in dec]
            if progress:
                progress(i // batch + 1)
    model.train()
    return outs


class Validation(TrainerCallback):
    """Validation by transcription every eval_steps, progress.json, best adapter, early stopping, PAUSE file."""

    def __init__(self, out_dir, info, val, processor, prompt, eval_steps, patience):
        self.out_dir, self.val, self.processor, self.prompt = out_dir, val, processor, prompt
        self.eval_steps, self.patience = eval_steps, patience
        self.file, self.pause, self.paused, self.model, self.last_write = out_dir / "progress.json", out_dir / "PAUSE", False, None, 0
        old = json.loads(self.file.read_text()) if self.file.exists() else {}
        self.p = dict(info, phase="loading", step=0, max_steps=None, eval_done=0, eval_total=math.ceil(len(val) / 32), losses=old.get("losses", []),
                      evals=old.get("evals", []), best=old.get("best"), train_seconds=old.get("train_seconds", 0.0),
                      eval_seconds=old.get("eval_seconds", 0.0), steps_timed=old.get("steps_timed", 0),
                      evals_timed=old.get("evals_timed", 0), checkpoint=old.get("checkpoint"), pid=os.getpid())
        self.audios = None
        self.t_step = None

    def write(self, force=False):
        if force or time.time() - self.last_write > 1:
            self.p["updated"] = datetime.datetime.now().isoformat(timespec="seconds")
            tmp = self.file.with_suffix(".tmp"); tmp.write_text(json.dumps(self.p, indent=1)); tmp.replace(self.file)
            self.last_write = time.time()

    def on_train_begin(self, args, state, control, model=None, **kw):
        self.model = model
        # keep only the history up to the checkpoint we resume from
        self.p["evals"] = [e for e in self.p["evals"] if e["step"] <= state.global_step]
        self.p["losses"] = [l for l in self.p["losses"] if l[0] <= state.global_step]
        self.p["best"] = min(self.p["evals"], key=lambda e: e["selection_wer"]) if self.p["evals"] else None
        self.p.update(max_steps=state.max_steps, step=state.global_step, phase="training"); self.t_step = time.time(); self.write(True)

    def on_log(self, args, state, control, logs=None, **kw):
        if logs and "loss" in logs:
            self.p["losses"].append([state.global_step, float(logs["loss"])]); self.write()

    def on_step_end(self, args, state, control, **kw):
        now = time.time(); self.p["train_seconds"] += now - (self.t_step or now); self.t_step = now; self.p["steps_timed"] += 1
        self.p["step"] = state.global_step
        if self.pause.exists() and not self.paused:
            self.paused = True; self.p["phase"] = "pausing"; control.should_save = True; control.should_training_stop = True
        if state.global_step % self.eval_steps == 0:
            self.evaluate(state, control)
        self.write()
        return control

    def evaluate(self, state, control):
        t0 = time.time(); self.p["phase"] = "validating"; self.write(True)
        if self.audios is None:
            self.audios = [load_audio(a) for a in self.val.audio]
        self.p["eval_done"] = 0
        def tick(n):
            self.p["eval_done"] = n; self.write()
        hyp = [clean(h) or " " for h in transcribe(self.model, self.processor, self.prompt, self.audios, progress=tick)]
        ref = [clean(t) for t in self.val.text]
        e = {"step": state.global_step}
        for dom in sorted(self.val.domain.unique()):
            m = np.where(self.val.domain.values == dom)[0]
            e[f"wer_{dom}"] = jiwer.wer([ref[i] for i in m], [hyp[i] for i in m])
        e["selection_wer"] = float(np.mean([v for k, v in e.items() if k.startswith("wer_")]))
        self.p["evals"].append(e); self.p["eval_seconds"] += time.time() - t0; self.p["evals_timed"] += 1
        print(f"step {state.global_step}: " + ", ".join(f"{k} {v:.4f}" for k, v in e.items() if k != "step"), flush=True)
        if self.p["best"] is None or e["selection_wer"] < self.p["best"]["selection_wer"]:
            self.p["best"] = e
            best = self.out_dir / "best"; shutil.rmtree(best, ignore_errors=True)
            self.model.save_pretrained(best); (best / "step.txt").write_text(str(state.global_step))
        steps = [x["step"] for x in self.p["evals"]]
        if self.patience and len(steps) - 1 - steps.index(self.p["best"]["step"]) >= self.patience:
            self.p["early_stopped"] = state.global_step; control.should_training_stop = True
            print(f"Early stop at step {state.global_step} (best step {self.p['best']['step']})", flush=True)
        control.should_save = True                     # resume point aligned with the validation history
        self.p["phase"] = "training"; self.t_step = time.time(); self.write(True)

    def on_save(self, args, state, control, **kw):
        self.p["checkpoint"] = f"checkpoint-{state.global_step}"; self.write(True)


def latest_complete_checkpoint(out_dir):
    cks = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]), reverse=True)
    for c in cks:
        if all((c / f).exists() for f in ("trainer_state.json", "optimizer.pt", "scheduler.pt", "adapter_model.safetensors")):
            return str(c)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="Q", choices=[k for k, v in C.RUNS.items() if v.get("backend") == "qwen_asr"])
    ap.add_argument("--seed", type=int, default=C.SEEDS[0])
    ap.add_argument("--corpus", default=C.CORPUS_NAME)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    run = C.RUNS[a.run]; T = dict(C.TRAIN)
    set_seed(a.seed)
    out_dir = models_dir(a.corpus) / (f"{a.run}_seed{a.seed}" + ("_SMOKE" if a.smoke else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "run_info.json").exists():
        print("This run is already finished:", out_dir); return

    df = load_split(a.corpus, ["train", "val"])
    train = df[(df.part == "train") & df.domain.isin(run["domains"])]
    val = df[(df.part == "val") & df.domain.isin(run["domains"])]
    if train.empty or val.empty:
        die(f"run {a.run}: no train or validation data")
    if a.smoke:
        train = train.groupby("domain").head(24); val = val.groupby("domain").head(8)
        T.update(eval_steps=2, logging_steps=1, warmup_steps=0)
    train, val = train.reset_index(drop=True), val.reset_index(drop=True)
    if not (out_dir / "data_stats.json").exists():
        import data_stats
        data_stats.run_stats(train, val, out_dir)
    print(f"Run {a.run} ({run['label']}), seed {a.seed}: train {len(train)}, val {val.domain.value_counts().to_dict()}", flush=True)

    from qwen_asr import Qwen3ASRModel
    wrapper = Qwen3ASRModel.from_pretrained(run["base_model"], dtype=torch.bfloat16, device_map=None)
    model, processor = wrapper.model, wrapper.processor
    patch_outer_forward(model)
    prompt = processor.apply_chat_template([[{"role": "system", "content": ""}, {"role": "user", "content": [{"type": "audio", "audio": None}]}]],
                                           add_generation_prompt=True, tokenize=False)[0]
    model = get_peft_model(model, LoraConfig(r=run["rank"], lora_alpha=C.ALPHA_OVER_RANK * run["rank"], target_modules=C.QWEN_LORA_TARGETS,
                                             lora_dropout=C.LORA_DROPOUT, bias="none"))
    model.print_trainable_parameters()
    if T["gradient_checkpointing"]:
        model.base_model.model.thinker.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        # non-reentrant checkpointing: no need for enable_input_require_grads (not implemented by Qwen3-ASR)
    model.to("cuda")

    train_ds = [dict(audio=r.audio, text=r.text) for r in train.sample(frac=1, random_state=a.seed).itertuples()]
    args = TrainingArguments(
        output_dir=str(out_dir), seed=a.seed, data_seed=a.seed,
        per_device_train_batch_size=T["batch_size"], gradient_accumulation_steps=T["gradient_accumulation"],
        learning_rate=T["learning_rate"], lr_scheduler_type=T["lr_scheduler"], warmup_steps=T["warmup_steps"],
        num_train_epochs=T["num_train_epochs"], max_steps=4 if a.smoke else -1, bf16=True,
        save_strategy="steps", save_steps=10**9, logging_steps=T["logging_steps"], save_total_limit=T["save_total_limit"],   # saved when the validation callback asks
        remove_unused_columns=False, dataloader_num_workers=T["num_workers"], report_to=[], disable_tqdm=True,
    )
    info = dict(run=a.run, seed=a.seed, label=run["label"], rank=run["rank"], train_clips=len(train))
    val_cb = Validation(out_dir, info, val, processor, prompt, T["eval_steps"], T.get("early_stopping_patience"))
    trainer = CastTrainer(model=model, args=args, train_dataset=train_ds, data_collator=Collator(processor, prompt), callbacks=[val_cb])
    resume = latest_complete_checkpoint(out_dir)
    print("Resuming from " + resume if resume else "Starting fresh", flush=True)
    (out_dir / "PAUSE").unlink(missing_ok=True)
    trainer.train(resume_from_checkpoint=resume)

    if val_cb.paused:
        (out_dir / "PAUSE").unlink(missing_ok=True); val_cb.p["phase"] = "paused"; val_cb.write(True)
        print(f"Paused at step {trainer.state.global_step}. Run again to continue.", flush=True); sys.exit(PAUSED_EXIT)

    final = out_dir / "final"; shutil.rmtree(final, ignore_errors=True)
    shutil.copytree(out_dir / "best", final)
    p = val_cb.p
    pd.DataFrame(p["evals"]).to_csv(out_dir / "validation_history.csv", index=False)
    pd.DataFrame(p["losses"], columns=["step", "loss"]).to_csv(out_dir / "loss_history.csv", index=False)
    import transformers, peft
    run_info = dict(run=a.run, seed=a.seed, label=run["label"], domains=run["domains"], rank=run["rank"], alpha=C.ALPHA_OVER_RANK * run["rank"],
                    train_clips=len(train), val_clips=val.domain.value_counts().to_dict(), train_by_source=train.source.value_counts().to_dict(),
                    best_step=(p["best"] or {}).get("step"), best_validation=p["best"], total_steps=trainer.state.global_step,
                    max_steps=trainer.state.max_steps, early_stopped_at=p.get("early_stopped"), training_config=T,
                    training_hours=round((p["train_seconds"] + p["eval_seconds"]) / 3600, 2),
                    finished=datetime.datetime.now().isoformat(timespec="seconds"),
                    gpu=torch.cuda.get_device_name(0), torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__,
                    python=platform.python_version(), corpus=a.corpus,
                    split_sha256=json.loads((corpus_dir(a.corpus) / "split.lock.json").read_text())["split_sha256"],
                    base_model=run["base_model"], backend="qwen_asr", lora_targets=C.QWEN_LORA_TARGETS, lora_dropout=C.LORA_DROPOUT,
                    trainable_params_exact=int(sum(x.numel() for x in model.parameters() if x.requires_grad)),
                    total_params=int(sum(x.numel() for x in model.parameters())),
                    train_hours_audio=round(train.duration.sum() / 3600, 3), val_hours_audio=round(val.duration.sum() / 3600, 3),
                    train_by_domain=train.domain.value_counts().to_dict(), train_groups=int(train.group_key.nunique()),
                    peak_gpu_memory_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), validation_history=p["evals"])
    (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2, ensure_ascii=False))
    p["phase"] = "done"; val_cb.write(True)
    print(json.dumps({k: v for k, v in run_info.items() if k != "validation_history"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
