"""Paths, the one text normalization used everywhere, and the guarded access to the split."""
import hashlib, json, re, sys
from pathlib import Path
import pandas as pd

PIPELINE = Path(__file__).resolve().parent
ASR_ROOT = PIPELINE.parent
DATA_DIR = ASR_ROOT / "data"                # audio paths in corpus.csv are relative to this


def corpus_dir(name): return PIPELINE / "data" / name
def models_dir(name): return PIPELINE / "models" / name
def results_dir(name): return PIPELINE / "results" / name
def resolve(rel): return str(DATA_DIR / rel)


def normalize(text):
    """Training targets and evaluation text: no tashkeel/tatweel, Latin lowercased."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"[ؗ-ًؚ-ْ]", "", text)
    return re.sub(r"ـ", "", text).lower().strip()


def clean(text):
    """Scoring text: normalize() without punctuation, single spaces."""
    return " ".join(re.sub(r"[^\w\s]", " ", normalize(text)).split())


FOLDS = (("[أإآٱ]", "ا"), ("ى", "ي"), ("ة", "ه"), ("ؤ", "و"), ("ئ", "ي"), ("ء", ""),
         ("ڭ", "ك"), ("گ", "ك"), ("ڤ", "ف"), ("پ", "ب"))


def fold(text):
    """Merge Arabic orthographic variants."""
    for a, b in FOLDS:
        text = re.sub(a, b, text)
    return " ".join(text.split())


def sentence_key(text): return fold(clean(text))
def sha256(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def die(msg): sys.exit(f"ERROR: {msg}")


def load_split(corpus, parts):
    """The only way any script reads the split. It stops if split.csv was changed after locking."""
    d = corpus_dir(corpus)
    if not (d / "split.lock.json").exists():
        die(f"no locked split for corpus '{corpus}'. Run 02_make_split.py first.")
    lock = json.loads((d / "split.lock.json").read_text())
    if sha256(d / "split.csv") != lock["split_sha256"]:
        die("split.csv does not match its lock: it was edited after it was frozen.")
    df = pd.read_csv(d / "split.csv", keep_default_na=False)
    return df[df.part.isin(parts)].reset_index(drop=True)
