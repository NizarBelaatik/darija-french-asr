"""All settings of the pipeline. Everything the article reports is decided here."""

CORPUS_NAME = "v7"          # name of this corpus + split; a new name = a new independent experiment

# ---- data sources ---------------------------------------------------------
DODA_REVISION = "588aec51a3f007fa23082766ce801c483b5cc0bb"     # atlasia/DODa-audio-dataset
VALIDATOR_EXPORT = "metadata_4.csv"          # file in data/raw/validator_exports/ (only status == Validated is used)
# Unzip each video_chunker export into data/raw/chunker_exports/<name>/ .
# Domain of each export: "b2b" or "general". Exports not listed get CHUNKER_DEFAULT_DOMAIN.
CHUNKER_DOMAINS = {}
CHUNKER_DEFAULT_DOMAIN = "general"

MIN_DURATION = 0.2          # seconds; shorter clips are dropped
MAX_DURATION = 30.0         # Whisper sees at most 30 s

# ---- split ----------------------------------------------------------------
SPLIT_SEED = 42
VAL_FRACTION = 0.10
TEST_FRACTION = 0.10
# A group holding more than this share of its source always stays in training
# (held out, it would leave almost nothing of that source to train on).
MAX_HELDOUT_GROUP_SHARE = 0.35
# Sentences this long or longer may not appear on two sides of the split.
# Shorter ones ("واخا", "merci") are naturally repeated and are allowed.
MIN_WORDS_SENTENCE_LOCK = 4

# ---- training (same settings as the article, section 5.4) -------------------
BASE_MODEL = "openai/whisper-large-v3-turbo"
LORA_TARGETS = ["q_proj", "v_proj", "out_proj", "fc1", "fc2"]   # k_proj excluded
LORA_DROPOUT = 0.05
ALPHA_OVER_RANK = 2         # lora_alpha = 2 * r for every run
TRAIN = dict(
    batch_size=8, eval_batch_size=8, gradient_accumulation=1,
    learning_rate=3e-5, lr_scheduler="cosine", num_train_epochs=5, warmup_steps=200,
    logging_steps=50, eval_steps=250, save_total_limit=3, num_workers=4,
    # Validation loads its clips in the main process: extra workers there ran next to the 4 training
    # workers and filled the 15 GB of RAM (run D was killed by the OOM killer on 2026-11-10).
    # Data loading does not change the numbers, only memory and speed.
    eval_num_workers=0,
    # Early stopping: stop after this many validation checks in a row (x eval_steps = 1,000 steps) without a
    # new best. The kept model is the best checkpoint either way; on B (2026-11-10) and D the simulated stop
    # keeps exactly the same checkpoint as the full 5 epochs. 4 rather than 3 because B2B validation is noisy.
    early_stopping_patience=4,
    gradient_checkpointing=True,
)

# Each run trains on these domains and selects its checkpoint on the validation
# clips of those same domains (combined runs: mean of the per-domain WERs).
RUNS = {
    "A": dict(domains=["general"],        rank=32, label="general only, r=32"),
    "B": dict(domains=["b2b"],            rank=32, label="B2B only, r=32"),
    "C": dict(domains=["general", "b2b"], rank=32, label="combined, r=32"),
    "D": dict(domains=["general", "b2b"], rank=8,  label="combined, r=8"),
    "E": dict(domains=["general", "b2b"], rank=64, label="combined, r=64"),
    # Data-size runs (added 2026-11-22): B on a fraction of the business training clips. The subsets are nested
    # (25% inside 50% inside 100%) and keep the share of each source; validation is the full business validation.
    "B25": dict(domains=["b2b"], rank=32, label="B2B only, 25% of the business data, r=32", fraction=0.25),
    "B50": dict(domains=["b2b"], rank=32, label="B2B only, 50% of the business data, r=32", fraction=0.50),
    # Qwen3-ASR-1.7B (base of MoulSot-v0.3) on the same data as E; trained by 03q_train_qwen.py in .venv-qwen
    "Q": dict(domains=["general", "b2b"], rank=64, label="Qwen3-ASR-1.7B combined, r=64",
              base_model="Qwen/Qwen3-ASR-1.7B", backend="qwen_asr"),
}
# LoRA targets for Qwen3-ASR, chosen to match the Whisper ones: attention q/v/output and feed-forward projections
# of the audio encoder (q_proj, v_proj, out_proj, fc1, fc2) and of the language model (q_proj, v_proj, o_proj,
# gate_proj, up_proj, down_proj); key projections excluded as for Whisper.
QWEN_LORA_TARGETS = ["q_proj", "v_proj", "out_proj", "o_proj", "fc1", "fc2", "gate_proj", "up_proj", "down_proj"]
SEEDS = [42, 123, 2026]

# ---- evaluation --------------------------------------------------------------
BASELINES = [
    dict(name="MoulSot-v0.3", hf_id="atlasia/moulsot.v0.3", backend="qwen_asr"),
    dict(name="boumehdi-wav2vec2-large-xlsr", hf_id="boumehdi/wav2vec2-large-xlsr-moroccan-darija", backend="wav2vec2",
         revision="refs/pr/3"),   # main has only pytorch_model.bin (needs torch>=2.6); PR 3 = same weights as safetensors
    dict(name="TaloCreations-whisper-darija", hf_id="TaloCreations/whisper-darija-finetuned", backend="whisper"),
    dict(name="ychafiqui-whisper-small-darija", hf_id="ychafiqui/whisper-small-darija", backend="whisper"),
    dict(name="ychafiqui-whisper-medium-darija", hf_id="ychafiqui/whisper-medium-darija", backend="whisper"),
    dict(name="whisper-large-v3", hf_id="openai/whisper-large-v3", backend="whisper"),
    dict(name="whisper-large-v3-turbo", hf_id="openai/whisper-large-v3-turbo", backend="whisper"),
    dict(name="Qwen3-ASR-1.7B", hf_id="Qwen/Qwen3-ASR-1.7B", backend="qwen_asr"),   # MoulSot's base, not adapted
    dict(name="anaszil-whisper-turbo-darija", hf_id="openai/whisper-large-v3-turbo", backend="whisper",
         adapter="anaszil/whisper-large-v3-turbo-darija"),   # the repo is a LoRA adapter on whisper-large-v3-turbo
]

# What each system was trained on, for the comparison table (06_compare_systems.py). Checked 2026-11-16 on the
# model cards / blogs in `source`; "not documented" = the card does not say. darija_hours = labelled Darija
# speech used for fine-tuning (not the base model's pre-training).
SYSTEM_INFO = {
    "Qwen3-ASR-1.7B": dict(base="Qwen3-ASR-1.7B", params_m=2000, darija_hours=0, labels="none (not adapted)", french_script="Mixed",
                           data="general pre-training only", source="https://arxiv.org/abs/2601.21337"),
    "MoulSot-v0.3": dict(base="Qwen3-ASR-1.7B", params_m=2000, darija_hours=80, darija_hours_note="~80 h on the cards; ~102 h counted in the files by third parties",
                         labels="Gemini 2.5 Pro (automatic)", french_script="Latin", data="YouTube, 1,500 h raw pool",
                         source="https://www.atlasia.ma/blog/moulsot-darija-asr"),
    "boumehdi-wav2vec2-large-xlsr": dict(base="wav2vec2-large-xlsr-53", params_m=315, darija_hours=57, labels="MDVC corpus",
                                         french_script="not documented", data="MDVC (>1,000 h pool)",
                                         source="https://huggingface.co/boumehdi/wav2vec2-large-xlsr-moroccan-darija"),
    "TaloCreations-whisper-darija": dict(base="Whisper", params_m=None, darija_hours=None, labels="not documented",
                                         french_script="not documented", data="not documented",
                                         source="https://huggingface.co/TaloCreations/whisper-darija-finetuned"),
    "ychafiqui-whisper-small-darija": dict(base="whisper-small", params_m=244, darija_hours=None, labels="not documented",
                                           french_script="not documented", data="'Darija Speech to Text' (size not documented)",
                                           source="https://huggingface.co/ychafiqui/whisper-small-darija"),
    "ychafiqui-whisper-medium-darija": dict(base="whisper-medium", params_m=769, darija_hours=None, labels="not documented",
                                            french_script="not documented", data="not documented",
                                            source="https://huggingface.co/ychafiqui/whisper-medium-darija"),
    "anaszil-whisper-turbo-darija": dict(base="whisper-large-v3-turbo", params_m=809, darija_hours=None, labels="not documented",
                                         french_script="not documented", data="not documented",
                                         source="https://huggingface.co/anaszil/whisper-large-v3-turbo-darija"),
    "whisper-large-v3": dict(base="-", params_m=1550, darija_hours=0, labels="-", french_script="-",
                             data="no Darija fine-tuning (general multilingual pre-training)", source="https://huggingface.co/openai/whisper-large-v3"),
    "whisper-large-v3-turbo": dict(base="-", params_m=809, darija_hours=0, labels="-", french_script="-",
                                   data="no Darija fine-tuning (general multilingual pre-training)", source="https://huggingface.co/openai/whisper-large-v3-turbo"),
}
OUR_SYSTEM_INFO = dict(base="whisper-large-v3-turbo + LoRA", labels="human-verified", french_script="Latin",
                       data="DODa (public) + our business speech")
BOOTSTRAP_RESAMPLES = 10000
# Planned paired comparisons. Letters are runs; other names are baselines.
COMPARISONS = [("E", "C"), ("C", "D"), ("E", "D"), ("B", "C"), ("E", "B"),
               ("E", "MoulSot-v0.3"), ("C", "MoulSot-v0.3"), ("D", "MoulSot-v0.3"), ("B", "MoulSot-v0.3"), ("A", "B"),
               ("Q", "E"), ("Q", "MoulSot-v0.3"), ("Q", "Qwen3-ASR-1.7B"),
               ("B25", "B"), ("B50", "B"), ("B25", "MoulSot-v0.3"), ("B50", "MoulSot-v0.3")]
COMMERCIAL_TERMS = set("""prix tarif tarifs contact contacts plateforme prospect prospects offre offres abonnement
devis facture factures société entreprise email mail lien whatsapp gratuit gratuite client clients commercial
commerciale remise pack crm base données fichier fichiers démo paiement secteur région gérant directeur marketing
campagne campagnes filtres export""".split())
