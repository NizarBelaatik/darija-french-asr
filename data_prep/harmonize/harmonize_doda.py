"""
harmonize_doda.py: rewrite French words that DODa writes in Arabic letters into Latin script,
so that DODa follows our convention (Darija in Arabic script, French in Latin script).

The work is done on WORDS, not sentences. DODa has ~11.5k distinct words, and one validated
word decision fixes every sentence that contains the word.

Steps (run in order, each one can be re-run):

  python harmonize_doda.py vocab                 # 1. distinct DODa words + counts + example sentences
  python harmonize_doda.py classify [--limit N]  # 2. Gemini labels each word (cached, resumable)
  python harmonize_doda.py review                # 3. word list for human validation (review_words.csv)
      -> open review_words.csv, fill the "decision" column:
         ok      = accept the proposed Latin form
         no      = keep the Arabic word unchanged
         <text>  = your own corrected form (replaces the proposal)
         (empty) = undecided, not applied
  python harmonize_doda.py apply                 # 4. apply validated decisions -> changed sentences only

Two word sets, chosen with --set (before the step name):
  --set doda  (default)  DODa (public)                         -> data/harmonize/doda/
  --set ours             our recordings, elicited, calls, podcasts -> data/harmonize/ours/
Our own data is never sent by this script; for "ours" the chunk files are uploaded by hand
(export-chunks -> chat -> import-merged).

  python harmonize_doda.py --set ours vocab
  python harmonize_doda.py --set ours export-chunks --size 1000
  python harmonize_doda.py --set ours import-merged <answers.txt>
  python harmonize_doda.py --set ours review
  python harmonize_doda.py --set ours apply
"""

import argparse, collections, csv, json, os, re, sys, time
from pathlib import Path

import pandas as pd
import requests

ASR_ROOT = Path(__file__).resolve().parents[2]
CORPUS = ASR_ROOT / "pipeline" / "data" / "v7" / "corpus.csv"
SETS = {
    "doda": dict(sources=["doda"],
                 origin="a corpus that wrote EVERYTHING in Arabic script, so some French words are written in Arabic letters"),
    "ours": dict(sources=["recordings", "elicited", "calls", "podcasts"],
                 origin="a corpus that already writes most French in Latin script, but some French words were still "
                        "written in Arabic letters. Only the Arabic-script words are in the file"),
}


def configure(name):
    """Point every path at the chosen word set."""
    g = globals()
    g["SET"], g["SOURCES"] = name, SETS[name]["sources"]
    g["OUT"] = ASR_ROOT / "data" / "harmonize" / name
    g["VOCAB"] = OUT / "vocab.csv"
    g["CACHE"] = OUT / "gemini_labels.jsonl"     # one JSON line per word; never deleted, makes step 2 resumable
    g["REVIEW"] = OUT / "review_words.csv"
    g["CHANGED"] = OUT / "changed_sentences.csv"
    g["HARMONIZED"] = OUT / "harmonized.csv"     # id, text, new_text for every clip of the set
    g["CHUNKS"] = OUT / "claude_chat"


CLIP_FIXES = ASR_ROOT / "data" / "harmonize" / "clip_corrections.csv"   # written by review_app.py

configure("doda")

DEFAULT_MODEL = "gemini-3.5-flash"
BATCH = 120          # words per request
# Arabic letters and diacritics only: punctuation (، ؛ ؟) and Arabic digits are NOT part of a word
ARABIC_WORD = re.compile("[\\u0621-\\u065F\\u0670-\\u06D3\\u06D5\\u0750-\\u077F\\u08A0-\\u08FF]+")

PROMPT = """You are an expert in Moroccan Darija and French, annotating an ASR corpus.

Our transcription convention: Darija is written in Arabic script, French is written in Latin script.
The corpus below wrote EVERYTHING in Arabic script, so some French words are written in Arabic letters.
For each word, decide whether it is a French word (or French-origin word) written in Arabic letters, and if so
give its correct French spelling in Latin script.

Rules:
- "french": the word is French or of clear French origin, INCLUDING loanwords integrated in Darija
  (e.g. سوبرمارشي -> supermarché, طوموبيل -> automobile, البريزونطاسيون -> la présentation, الطوبيس -> l'autobus,
  تيليفون -> téléphone, فاكتورة -> facture). Set "integrated" true if the word is a common, fully integrated
  Darija loanword (طوموبيل, بلاصة, طوبيس), false if it sounds like French spoken as French.
- The Arabic article ال attached to a French word becomes the French article (le / la / l' / les) chosen by
  gender and number: البلاكة -> la plaque.
- A Darija prefix (ف, ل, ب, و, ك, د) attached to a French word is kept in Arabic, separated by a space:
  فالطوبيس -> ف l'autobus, بالتيليفون -> ب le téléphone.
- "hybrid": French stem with a Darija suffix or Darija plural/verb morphology that cannot be separated
  without changing what was said (تيليفونك, كيشارجي, التجويجات). Give your best Latin proposal anyway, or "".
- "darija": native Darija, Arabic (MSA), Spanish-origin, Amazigh-origin, names of people or places, or anything
  that is not French. "latin" must be "".
- "unclear": you are not sure. Give your best proposal.
- Spell French correctly with accents. Do not translate Darija words into French; only change script.
- "confidence": number from 0 to 1.

Each item gives the word and up to two example sentences in which it occurs.
Return a JSON array with one object per input word, in the same order, with keys:
w (the word, unchanged), label ("french" | "hybrid" | "darija" | "unclear"), integrated (true/false),
latin (string), confidence (number).

Items:
"""

SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "w": {"type": "STRING"},
            "label": {"type": "STRING", "enum": ["french", "hybrid", "darija", "unclear"]},
            "integrated": {"type": "BOOLEAN"},
            "latin": {"type": "STRING"},
            "confidence": {"type": "NUMBER"},
        },
        "required": ["w", "label", "integrated", "latin", "confidence"],
    },
}


def words(text):
    return ARABIC_WORD.findall(str(text))


# ---------------------------------------------------------------- step 1
def cmd_vocab(_):
    d = pd.read_csv(CORPUS)
    d = d[d.source.isin(SOURCES)]
    count, examples = collections.Counter(), collections.defaultdict(list)
    for t in d.text:
        for w in words(t):
            count[w] += 1
            ex = examples[w]
            if len(ex) < 2 and t not in ex:
                ex.append(t)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [{"word": w, "count": c, "example1": examples[w][0],
             "example2": examples[w][1] if len(examples[w]) > 1 else ""} for w, c in count.most_common()]
    pd.DataFrame(rows).to_csv(VOCAB, index=False)
    print(f"{SET}: {len(d)} sentences, {sum(count.values())} words, {len(rows)} distinct -> {VOCAB}")


# ---------------------------------------------------------------- step 2
def load_cache():
    done = {}
    if CACHE.exists():
        for line in CACHE.open(encoding="utf-8"):
            r = json.loads(line)
            done[r["w"]] = r
    return done


KEYS_FILE = Path(__file__).with_name("gemini_keys.txt")   # one key per line; git-ignored


class Stop(Exception):
    """Every key is out of quota, or Gemini keeps failing: stop cleanly (finished words are cached)."""


def load_keys():
    keys = []
    if KEYS_FILE.exists():
        keys = [l.strip() for l in KEYS_FILE.read_text().splitlines() if l.strip() and not l.startswith("#")]
    env_file = Path(__file__).with_name(".env")           # GEMINI_API_KEY_1=..., GEMINI_API_KEY_2=... (git-ignored)
    if env_file.exists():
        for l in env_file.read_text().splitlines():
            name, _, val = l.partition("=")
            if name.strip().startswith("GEMINI_API_KEY") and val.strip():
                keys.append(val.strip().strip("'\""))
    keys += [k.strip() for k in os.environ.get("GEMINI_API_KEYS", "").split(",") if k.strip()]
    if os.environ.get("GEMINI_API_KEY"):
        keys.append(os.environ["GEMINI_API_KEY"])
    keys = list(dict.fromkeys(keys))
    if not keys:
        sys.exit(f"no key: put keys in {KEYS_FILE} (one per line) or set GEMINI_API_KEY")
    return keys


def quota_kind(resp):
    """'day' if the key's daily quota (or a zero quota) is used up, else 'minute' with seconds to wait."""
    try:
        err = resp.json()["error"]
    except Exception:
        return "minute", 60
    wait, daily = 60, False
    for d in err.get("details", []):
        if d.get("@type", "").endswith("QuotaFailure"):
            for v in d.get("violations", []):
                if "PerDay" in v.get("quotaId", "") or str(v.get("quotaValue", "")) == "0":
                    daily = True
        if d.get("@type", "").endswith("RetryInfo"):
            wait = int(float(d.get("retryDelay", "60s").rstrip("s"))) + 2
    return ("day", 0) if daily else ("minute", wait)


class Gemini:
    def __init__(self, model, keys):
        self.model, self.keys, self.k = model, keys, 0
        self.url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def ask(self, items):
        body = "\n".join(json.dumps({"w": r.word, "examples": [e for e in (r.example1, r.example2) if isinstance(e, str) and e]},
                                    ensure_ascii=False) for r in items)
        payload = {
            "contents": [{"role": "user", "parts": [{"text": PROMPT + body}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json", "responseSchema": SCHEMA},
        }
        busy = 0
        while True:
            if self.k >= len(self.keys):
                raise Stop(f"all {len(self.keys)} keys reached their daily limit")
            try:
                r = requests.post(self.url, headers={"x-goog-api-key": self.keys[self.k]}, json=payload, timeout=300)
            except requests.RequestException as e:
                r = None; print(f"  network error: {e}")
            if r is not None and r.status_code == 429:
                kind, wait = quota_kind(r)
                if kind == "day":
                    print(f"  key {self.k + 1}/{len(self.keys)} reached its daily limit, switching")
                    self.k += 1; continue
                print(f"  key {self.k + 1}: per-minute limit, waiting {wait}s"); time.sleep(wait); continue
            if r is not None and r.status_code in (401, 403):
                print(f"  key {self.k + 1}/{len(self.keys)} refused (HTTP {r.status_code}: suspended or invalid), skipping it")
                self.k += 1; continue
            if r is None or r.status_code in (500, 502, 503, 504):
                busy += 1
                if busy > 10:
                    raise Stop("Gemini is overloaded (10 failures in a row); try again later")
                wait = min(30 * busy, 300)
                print(f"  HTTP {getattr(r, 'status_code', '-')} (busy), waiting {wait}s"); time.sleep(wait); continue
            if r.status_code != 200:
                raise Stop(f"HTTP {r.status_code}: {r.text[:300]}")
            text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text)


def ask_gemini(model, key, items):          # kept for quick tests
    return Gemini(model, [key]).ask(items)


def cmd_classify(a):
    gem = Gemini(a.model, load_keys())
    print(f"{len(gem.keys)} key(s) loaded")
    vocab = pd.read_csv(VOCAB, keep_default_na=False)
    done = load_cache()
    todo = [r for r in vocab.itertuples() if r.word not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(done)} words cached, {len(todo)} to label with {a.model}")
    with CACHE.open("a", encoding="utf-8") as f:
        for i in range(0, len(todo), BATCH):
            batch = todo[i: i + BATCH]
            try:
                res = gem.ask(batch)
            except Stop as e:
                left = len(todo) - i
                print(f"\nSTOPPED: {e}. {left} words left; run the same command again later to continue.")
                sys.exit(3)
            by_w = {x["w"]: x for x in res}
            missing = 0
            for r in batch:
                x = by_w.get(r.word)
                if x is None:
                    missing += 1; continue          # left uncached, retried on the next run
                x["model"] = a.model
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {i + len(batch)}/{len(todo)}  (missing in answer: {missing})")
            time.sleep(a.sleep)


# ---------------------------------------------------------------- step 2b: Claude chat (manual upload)
CHAT_PROMPT = """You are an expert in Moroccan Darija and French, annotating an ASR corpus.

Our transcription convention: Darija is written in Arabic script, French is written in Latin script.
The attached file comes from {origin}. Each line of the file is:  id <TAB> word <TAB> example sentence.

Find every word that is French or of clear French origin written in Arabic letters, and give its correct
French spelling in Latin script.

Rules:
- Include loanwords integrated in Darija: سوبرمارشي -> supermarché, طوموبيل -> automobile, تيليفون -> téléphone,
  الطوبيس -> l'autobus, البريزونطاسيون -> la présentation, فاكتورة -> facture, بلاصة -> place.
- The Arabic article ال attached to a French word becomes the French article (le / la / l' / les), chosen by
  gender and number: البلاكة -> la plaque, الشيبس -> les chips.
- A Darija prefix (ف, ل, ب, و, ك, د) attached to a French word stays in Arabic, separated by a space:
  فالطوبيس -> ف l'autobus, بالتيليفون -> ب le téléphone.
- label "hybrid": French stem with a Darija suffix or Darija verb/plural morphology that cannot be separated
  without changing what was said (تيليفونك, كيشارجي). Give your best Latin form anyway, or leave it empty.
- label "unclear": you are not sure it is French.
- Do NOT list native Darija, Arabic (MSA), Spanish-origin, Amazigh-origin words, or names of people/places.
- Spell French correctly with accents. Never translate a Darija word into French; only change the script.
- Go through EVERY line of the file; do not stop early.

Output: ONLY the French / hybrid / unclear words, one per line, in a single code block, with fields separated by |
  id|word|label|integrated|latin|confidence
label = french, hybrid or unclear; integrated = yes if it is a common, fully integrated Darija loanword
(طوموبيل, بلاصة, طوبيس), no if it sounds like French spoken as French; confidence = number from 0 to 1.
After the code block, write one line:  CHECKED <number of lines you went through>
Words you do not list are treated as Darija (no change).
"""


def cmd_export_chunks(a):
    vocab = pd.read_csv(VOCAB, keep_default_na=False)
    done = load_cache()
    todo = vocab[~vocab.word.isin(done)].reset_index(drop=True)
    CHUNKS.mkdir(parents=True, exist_ok=True)
    for old in CHUNKS.glob("chunk_*.tsv"):
        old.unlink()
    n = 0
    for n, s in enumerate(range(0, len(todo), a.size), 1):
        part = todo.iloc[s: s + a.size]
        with (CHUNKS / f"chunk_{n:02d}.tsv").open("w", encoding="utf-8") as f:
            for i, r in part.iterrows():
                ex = str(r.example1).replace("\t", " ").replace("\n", " ")
                f.write(f"{i + 1}\t{r.word}\t{ex}\n")
    (CHUNKS / "PROMPT.txt").write_text(CHAT_PROMPT.replace("{origin}", SETS[SET]["origin"]), encoding="utf-8")
    print(f"{len(todo)} words left -> {n} files of up to {a.size} words in {CHUNKS}")
    print(f"prompt: {CHUNKS / 'PROMPT.txt'}")
    print(f"save each answer as {CHUNKS}/answer_NN.txt (same number as the chunk), then run: import-chat")


def cmd_import_chat(_):
    done = load_cache()
    added = 0
    with CACHE.open("a", encoding="utf-8") as f:
        for ch in sorted(CHUNKS.glob("chunk_*.tsv")):
            ans = ch.with_name(ch.name.replace("chunk_", "answer_").replace(".tsv", ".txt"))
            if not ans.exists():
                print(f"{ch.name}: no answer yet"); continue
            rows = [l.rstrip("\n").split("\t") for l in ch.open(encoding="utf-8") if l.strip()]
            words_by_id = {r[0]: r[1] for r in rows}
            text = ans.read_text(encoding="utf-8")
            m = re.search(r"CHECKED\s+(\d+)", text)
            checked = int(m.group(1)) if m else None
            found, bad = {}, 0
            for line in text.splitlines():
                p = [x.strip() for x in line.strip().strip("`").split("|")]
                if len(p) < 6 or not p[0].isdigit():
                    continue
                if words_by_id.get(p[0]) != p[1] or p[2] not in ("french", "hybrid", "unclear"):
                    bad += 1; continue
                try:
                    conf = float(p[5])
                except ValueError:
                    conf = None
                found[p[1]] = {"w": p[1], "label": p[2], "integrated": p[3].lower() in ("yes", "true", "oui"),
                               "latin": p[4], "confidence": conf, "model": "claude-chat"}
            warn = "" if checked == len(rows) else f"  WARNING: CHECKED={checked}, file has {len(rows)} lines"
            print(f"{ch.name}: {len(found)} flagged, {bad} lines rejected (id/word mismatch){warn}")
            if checked is None or checked < len(rows) * 0.98:
                print(f"  skipped: answer incomplete, ask Claude to continue or redo this file"); continue
            for w in words_by_id.values():
                if w in done:
                    continue
                x = found.get(w) or {"w": w, "label": "darija", "integrated": False, "latin": "",
                                     "confidence": None, "model": "claude-chat (not listed)"}
                f.write(json.dumps(x, ensure_ascii=False) + "\n"); done[w] = x; added += 1
    print(f"{added} words added to {CACHE.name}; {len(done)} labelled in total")


def cmd_import_merged(a):
    """One file with all Claude-chat answers (id|word|label|integrated|latin|confidence).
    Matched by WORD, not id (chat answers sometimes renumber ids). Words of the chunks that are not
    listed become darija. If a word is listed several times, the most frequent (label, latin) wins."""
    done = load_cache()
    chunk_words = []
    for ch in sorted(CHUNKS.glob("chunk_*.tsv")):
        chunk_words += [l.split("\t")[1] for l in ch.open(encoding="utf-8") if l.strip()]
    inv = set(chunk_words)
    answers = collections.defaultdict(list)
    unknown, overlap = [], []
    for line in Path(a.file).open(encoding="utf-8"):
        p = [x.strip() for x in line.strip().strip("`").split("|")]
        if len(p) < 6 or not p[0].isdigit() or p[2] not in ("french", "hybrid", "unclear"):
            continue
        if p[1] in inv:
            answers[p[1]].append(p)
        elif p[1] in done:
            overlap.append(p)
        else:
            unknown.append(p[1])
    # agreement with Gemini on words both labelled (useful for the paper)
    if overlap:
        same = sum(1 for p in overlap if done[p[1]]["label"] != "darija")
        print(f"{len(overlap)} words also labelled by Gemini: Gemini flagged {same} of them as non-darija too")
    print(f"{len(answers)} chunk words flagged, {len(unknown)} words not in the word list ignored: {unknown}")
    added = 0
    with CACHE.open("a", encoding="utf-8") as f:
        for w in chunk_words:
            if w in done:
                continue
            if w in answers:
                ps = answers[w]
                best = collections.Counter((p[2], p[4]) for p in ps).most_common(1)[0][0]
                p = next(p for p in ps if (p[2], p[4]) == best)
                try:
                    conf = float(p[5])
                except ValueError:
                    conf = None
                x = {"w": w, "label": p[2], "integrated": p[3].lower() in ("yes", "true", "oui"),
                     "latin": p[4], "confidence": conf, "model": "claude-chat", "n_answers": len(ps)}
            else:
                x = {"w": w, "label": "darija", "integrated": False, "latin": "", "confidence": None,
                     "model": "claude-chat (not listed)"}
            f.write(json.dumps(x, ensure_ascii=False) + "\n"); done[w] = x; added += 1
    print(f"{added} words added; {len(done)} labelled in total")


# ---------------------------------------------------------------- step 3
def cmd_review(_):
    vocab = pd.read_csv(VOCAB, keep_default_na=False)
    lab = pd.DataFrame(load_cache().values())
    m = vocab.merge(lab, left_on="word", right_on="w", how="left")
    print("labels:", m.label.value_counts(dropna=False).to_dict())
    rv = m[m.label.isin(["french", "hybrid", "unclear"])].copy()
    old = {}
    if REVIEW.exists():                      # keep decisions already typed in
        prev = pd.read_csv(REVIEW, keep_default_na=False)
        old = dict(zip(prev.word, prev.decision))
    rv["decision"] = rv.word.map(old).fillna("")
    order = {"french": 0, "unclear": 1, "hybrid": 2}
    rv = rv.sort_values(["label", "count"], key=lambda s: s.map(order) if s.name == "label" else -s)
    cols = ["word", "latin", "decision", "label", "integrated", "confidence", "count", "example1", "example2"]
    rv[cols].to_csv(REVIEW, index=False, encoding="utf-8-sig")
    print(f"{len(rv)} words to review -> {REVIEW}")
    print(f"they occur {int(rv['count'].sum())} times in {SET}")


# ---------------------------------------------------------------- step 4
def cmd_apply(_):
    rv = pd.read_csv(REVIEW, keep_default_na=False)
    rep = {}
    later = 0
    for r in rv.itertuples():
        dec = str(r.decision).strip()
        if dec.lower() in ("", "no"):
            continue
        if dec.lower() == "later":                 # flagged in review_app: not applied
            later += 1; continue
        rep[r.word] = r.latin if dec.lower() == "ok" else dec
    print(f"{len(rep)} validated word replacements" + (f" ({later} words still flagged 'later', not applied)" if later else ""))
    d = pd.read_csv(CORPUS)
    d = d[d.source.isin(SOURCES)][["id", "text"]].copy()
    # Whole-clip text corrections made while listening (review_app): they replace the transcript before the
    # word replacements, so a corrected clip is harmonised like any other.
    d["corrected"] = False
    fixes = CLIP_FIXES
    if fixes.exists():
        fx = pd.read_csv(fixes, keep_default_na=False, dtype=str)
        fx = fx[(fx.corrected_text.str.strip() != "") & fx.id.isin(d.id)]
        new = dict(zip(fx.id, fx.corrected_text.str.strip()))
        m = d.id.isin(new)
        d.loc[m, "base"] = d.loc[m, "id"].map(new)
        d.loc[m, "corrected"] = True
        flagged = pd.read_csv(fixes, keep_default_na=False, dtype=str)
        open_flags = int(((flagged.flag == "1") & flagged.id.isin(d.id)).sum())
        print(f"{int(m.sum())} clips with a corrected transcript" + (f"; {open_flags} clips still flagged for later" if open_flags else ""))
    d["base"] = d["base"].fillna(d.text) if "base" in d else d.text
    d["new_text"] = d.base.apply(lambda t: ARABIC_WORD.sub(lambda mt: rep.get(mt.group(0), mt.group(0)), t))
    ch = d[d.text != d.new_text]
    d[["id", "text", "new_text", "corrected"]].to_csv(HARMONIZED, index=False)
    ch[["id", "text", "new_text", "corrected"]].assign(ok="").to_csv(CHANGED, index=False, encoding="utf-8-sig")
    print(f"{len(ch)} of {len(d)} {SET} sentences changed -> {CHANGED}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", choices=list(SETS), default="doda")
    sp = p.add_subparsers(dest="cmd", required=True)
    sp.add_parser("vocab")
    c = sp.add_parser("classify")
    c.add_argument("--model", default=DEFAULT_MODEL)
    c.add_argument("--limit", type=int, default=0)
    c.add_argument("--sleep", type=float, default=4.0)
    e = sp.add_parser("export-chunks")
    e.add_argument("--size", type=int, default=1000)
    sp.add_parser("import-chat")
    im = sp.add_parser("import-merged")
    im.add_argument("file")
    sp.add_parser("review")
    sp.add_parser("apply")
    a = p.parse_args()
    configure(a.set)
    {"vocab": cmd_vocab, "classify": cmd_classify, "export-chunks": cmd_export_chunks,
     "import-chat": cmd_import_chat, "import-merged": cmd_import_merged, "review": cmd_review, "apply": cmd_apply}[a.cmd](a)


if __name__ == "__main__":
    main()
