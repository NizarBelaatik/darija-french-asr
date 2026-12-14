"""
review_app.py: web page to validate the harmonisation word lists, with the audio of each example,
and to correct or flag clip transcripts that do not match the audio.

    cd data_prep/harmonize
    ../../.venv/bin/python review_app.py              # this computer only: http://127.0.0.1:8765
    ../../.venv/bin/python review_app.py --network    # other devices on the local network, with an access key

Words: data/harmonize/<set>/review_words.csv, column "decision":
    ok      = accept the proposed Latin form
    no      = keep the Arabic word
    later   = flagged, come back later (not applied)
    <text>  = your corrected form
    (empty) = undecided
Clips: data/harmonize/clip_corrections.csv (id, source, original_text, corrected_text, flag, note, updated).
    A corrected transcript replaces the clip's text in "harmonize_doda.py apply" (then the word decisions are
    applied to it as well). Flagged clips are only a reminder. The locked v7 corpus itself is never modified.
Every click is saved immediately. At start-up both review files are copied to review_words.backup.csv.

--network listens on all interfaces but every request needs the access key printed at start-up
(the link already contains it). The audio includes private calls: share the link only with your validators,
and only on a network you trust.
"""
import argparse, datetime, json, mimetypes, re, secrets, shutil, socket, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd

ASR_ROOT = Path(__file__).resolve().parents[2]
ROOT = ASR_ROOT / "data" / "harmonize"
DATA_DIR = ASR_ROOT / "data"
CORPUS = ASR_ROOT / "pipeline" / "data" / "v7" / "corpus.csv"
FIXES = ROOT / "clip_corrections.csv"
FIX_COLS = ["id", "source", "original_text", "corrected_text", "flag", "note", "updated"]
SOURCES = {"doda": ["doda"], "ours": ["recordings", "elicited", "calls", "podcasts"]}
ARABIC_WORD = re.compile("[\\u0621-\\u065F\\u0670-\\u06D3\\u06D5\\u0750-\\u077F\\u08A0-\\u08FF]+")
CLIPS_PER_WORD = 3
LOCK = threading.Lock()
TOKEN = None            # set with --network
AUDIO = {}              # clip id -> absolute path (only corpus clips can be served)
INFO = {}               # clip id -> (source, original text, duration)
CLIPS = {}              # set -> word -> [clip id]


def path(s):
    if s not in SOURCES:
        raise ValueError(s)
    return ROOT / s / "review_words.csv"


def load(s):
    return pd.read_csv(path(s), keep_default_na=False, dtype=str)


def atomic_csv(df, f):
    tmp = f.with_suffix(".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(f)


def load_fixes():
    if not FIXES.exists():
        return pd.DataFrame(columns=FIX_COLS)
    return pd.read_csv(FIXES, keep_default_na=False, dtype=str)


def clip_json(cid, fixes):
    src, text, dur = INFO[cid]
    f = fixes.get(cid, {})
    return {"id": cid, "source": src, "text": text, "dur": dur, "fixed": f.get("corrected_text", ""),
            "flag": f.get("flag", "") == "1", "note": f.get("note", "")}


def index_clips():
    """For every word to review, up to CLIPS_PER_WORD clips containing it (shortest first: quicker to listen)."""
    d = pd.read_csv(CORPUS, keep_default_na=False)
    for r in d.itertuples():
        AUDIO[r.id] = DATA_DIR / r.audio
        INFO[r.id] = (r.source, r.text, round(float(r.duration), 1))
    for s, srcs in SOURCES.items():
        if not path(s).exists():
            continue
        wanted = set(load(s).word)
        found = {}
        for r in d[d.source.isin(srcs)].sort_values("duration").itertuples():
            for w in set(ARABIC_WORD.findall(r.text)) & wanted:
                lst = found.setdefault(w, [])
                if len(lst) < CLIPS_PER_WORD:
                    lst.append(r.id)
        CLIPS[s] = found
        print(f"  {s}: audio found for {len(found)} of {len(wanted)} words")


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json", headers=()):
        b = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype.startswith(("text", "application/json")) else ""))
        self.send_header("Content-Length", str(len(b)))
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(b)

    def allowed(self, u):
        if TOKEN is None:
            return True
        if parse_qs(u.query).get("key", [""])[0] == TOKEN:
            return True
        cookie = self.headers.get("Cookie", "")
        return f"rk={TOKEN}" in [c.strip() for c in cookie.split(";")]

    def do_GET(self):
        u = urlparse(self.path)
        if not self.allowed(u):
            return self.send(403, "Access key missing or wrong: use the full link printed by review_app.py", "text/plain")
        if u.path in ("/", "/quick"):
            hdr = [("Set-Cookie", f"rk={TOKEN}; Path=/; SameSite=Strict; HttpOnly")] if TOKEN else []
            return self.send(200, QUICK if u.path == "/quick" else PAGE, "text/html", hdr)
        if u.path == "/api/words":
            s = parse_qs(u.query).get("set", ["doda"])[0]
            with LOCK:
                rows = load(s).to_dict("records")
                fixes = {r["id"]: r for r in load_fixes().to_dict("records")}
            for r in rows:
                r["clips"] = [clip_json(c, fixes) for c in CLIPS.get(s, {}).get(r["word"], [])]
            return self.send(200, json.dumps(rows, ensure_ascii=False))
        if u.path == "/api/clips":
            with LOCK:
                fx = load_fixes()
                fixes = {r["id"]: r for r in fx.to_dict("records")}
            rows = [dict(clip_json(c, fixes), updated=fixes[c].get("updated", "")) for c in fx.id if c in INFO]
            return self.send(200, json.dumps(rows, ensure_ascii=False))
        if u.path.startswith("/audio/"):
            return self.audio(u.path[len("/audio/"):])
        self.send(404, "{}")

    def audio(self, cid):
        f = AUDIO.get(cid)                       # only corpus clips: no arbitrary paths
        if f is None or not f.exists():
            return self.send(404, "{}")
        data = f.read_bytes()
        ctype = mimetypes.guess_type(f.name)[0] or "audio/wav"
        rng = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if rng and (rng.group(1) or rng.group(2)):
            a = int(rng.group(1) or 0)
            b = int(rng.group(2)) if rng.group(2) else len(data) - 1
            part = data[a:b + 1]
            self.send_response(206)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Range", f"bytes {a}-{a + len(part) - 1}/{len(data)}")
            self.send_header("Content-Length", str(len(part)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            self.wfile.write(part)
            return
        self.send(200, data, ctype, [("Accept-Ranges", "bytes")])

    def do_POST(self):
        u = urlparse(self.path)
        if not self.allowed(u):
            return self.send(403, "{}")
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if u.path == "/api/decide":
            s, updates = req["set"], {x["word"]: x["decision"].strip() for x in req["updates"]}
            with LOCK:
                df = load(s)
                m = df.word.isin(updates)
                df.loc[m, "decision"] = df.loc[m, "word"].map(updates)
                atomic_csv(df, path(s))
                done = int((df.decision.str.strip() != "").sum())
            return self.send(200, json.dumps({"saved": int(m.sum()), "decided": done, "total": len(df)}))
        if u.path == "/api/clip":
            cid = req["id"]
            if cid not in INFO:
                return self.send(404, "{}")
            src, orig, _ = INFO[cid]
            with LOCK:
                fx = load_fixes()
                row = fx[fx.id == cid].to_dict("records")
                row = row[0] if row else {c: "" for c in FIX_COLS}
                if "text" in req:
                    t = " ".join(str(req["text"]).split())
                    row["corrected_text"] = "" if t == " ".join(orig.split()) else t
                if "flag" in req:
                    row["flag"] = "1" if req["flag"] else ""
                if "note" in req:
                    row["note"] = " ".join(str(req["note"]).split())
                row.update(id=cid, source=src, original_text=orig,
                           updated=datetime.datetime.now().isoformat(timespec="seconds"))
                fx = fx[fx.id != cid]
                if row["corrected_text"] or row["flag"] or row["note"]:
                    fx = pd.concat([fx, pd.DataFrame([row])[FIX_COLS]], ignore_index=True)
                atomic_csv(fx[FIX_COLS], FIXES)
                fixes = {r["id"]: r for r in fx.to_dict("records")}
            return self.send(200, json.dumps(clip_json(cid, fixes), ensure_ascii=False))
        self.send(404, "{}")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Word Review</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2330;--mute:#6b7383;--line:#e2e5eb;--ok:#1f8a4c;--okbg:#e6f5ec;
--no:#b4373b;--nobg:#fbeaea;--ed:#8a5a00;--edbg:#fff4dc;--acc:#2f5bd3;--accbg:#e8eefc;--fl:#9a3fb5;--flbg:#f6e9fb}
@media (prefers-color-scheme:dark){:root{--bg:#14171c;--card:#1c2027;--ink:#e6e8ec;--mute:#9aa2b1;--line:#2c323c;
--okbg:#163323;--nobg:#3a1c1e;--edbg:#3a2e12;--ok:#5bd08b;--no:#f08a8d;--ed:#f0c060;--acc:#7c9cff;--accbg:#1f2a44;--fl:#d79bf0;--flbg:#33213d}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--card);border-bottom:1px solid var(--line);padding:10px 16px;
display:flex;flex-wrap:wrap;gap:8px;align-items:center}
h1{font-size:16px;margin:0 12px 0 0}
select,input[type=search],input[type=number],input[type=text],button,textarea{font:inherit;padding:6px 10px;border:1px solid var(--line);border-radius:6px;
background:var(--card);color:var(--ink)}
input[type=number]{width:80px}
button{cursor:pointer}button:hover{border-color:var(--acc)}
.tabs{display:flex;border:1px solid var(--line);border-radius:7px;overflow:hidden}
.tabs button{border:0;border-radius:0}.tabs button.on{background:var(--acc);color:var(--card)}
.b-ok{background:var(--okbg);color:var(--ok);border-color:transparent;font-weight:600}
.b-no{background:var(--nobg);color:var(--no);border-color:transparent;font-weight:600}
.b-fl{background:var(--flbg);color:var(--fl);border-color:transparent;font-weight:600}
.b-clr{color:var(--mute)}
.bar{display:flex;gap:6px;align-items:center;flex-wrap:wrap;flex-basis:100%}
.lbl{color:var(--mute);font-size:12px}
.prog{margin-left:auto;color:var(--mute)}
.progbar{height:4px;background:var(--line);width:100%;flex-basis:100%;border-radius:2px;overflow:hidden}
.progbar i{display:block;height:100%;background:var(--ok);width:0}
main{padding:12px 16px 80px}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden}
th,td{padding:8px;border-bottom:1px solid var(--line);vertical-align:top;text-align:left}
th{font-size:12px;color:var(--mute);font-weight:600;background:var(--bg)}
th.s{cursor:pointer;user-select:none}th.s:hover{color:var(--acc)}
.ar{direction:rtl;font-size:18px;font-family:"Noto Naskh Arabic","Amiri",serif;white-space:nowrap}
.clip{display:flex;gap:8px;align-items:flex-start;margin-bottom:8px}
.clip.flagged{border-left:3px solid var(--fl);padding-left:6px}
.play{flex:none;width:30px;height:30px;border-radius:50%;padding:0;border:1px solid var(--line);background:var(--accbg);color:var(--acc);font-size:12px}
.play.on{background:var(--acc);color:var(--card)}
.mini{flex:none;padding:2px 6px;font-size:12px;border-radius:5px}
.mini.on{background:var(--flbg);color:var(--fl);border-color:transparent}
.txt{flex:1;min-width:0}
.ex{direction:rtl;text-align:right;color:var(--mute);font-size:13px}
.ex mark{background:var(--edbg);color:inherit;border-radius:3px;padding:0 2px}
.after{direction:rtl;text-align:right;font-size:13px}
.after b{color:var(--acc)}
.orig{direction:rtl;text-align:right;font-size:12px;color:var(--mute);text-decoration:line-through}
.badge{font-size:10px;padding:0 5px;border-radius:8px;background:var(--edbg);color:var(--ed);font-weight:600;white-space:nowrap}
.badge.fl{background:var(--flbg);color:var(--fl)}
.note{font-size:12px;color:var(--fl)}
.dur{font-size:11px;color:var(--mute)}
.editor{margin-top:4px;display:flex;flex-direction:column;gap:4px}
.editor textarea{width:100%;min-height:58px;direction:rtl;text-align:right;font-size:14px}
.editor .row{display:flex;gap:4px;flex-wrap:wrap}
.editor input{flex:1;min-width:120px}
td input.lat{width:100%;min-width:140px;font:inherit;padding:5px 7px;border:1px solid var(--line);border-radius:5px;
background:var(--card);color:var(--ink)}
.tag{font-size:11px;padding:1px 6px;border-radius:9px;background:var(--bg);border:1px solid var(--line);white-space:nowrap}
tr.st-ok{background:var(--okbg)}tr.st-no{background:var(--nobg)}tr.st-ed{background:var(--edbg)}tr.st-later{background:var(--flbg)}
tr:focus{outline:2px solid var(--acc);outline-offset:-2px}
.st{font-size:12px;font-weight:600}.st-ok .st{color:var(--ok)}.st-no .st{color:var(--no)}.st-ed .st{color:var(--ed)}.st-later .st{color:var(--fl)}
.sg{color:var(--ok);opacity:.75;font-weight:500}.sg.no{color:var(--no)}
.acts{display:flex;gap:4px;flex-wrap:wrap}.acts button{padding:4px 8px}
.pager{display:flex;gap:6px;align-items:center;margin:10px 0;flex-wrap:wrap}
.toast{position:fixed;bottom:16px;left:50%;transform:translateX(-50%);background:var(--ink);color:var(--bg);
padding:8px 14px;border-radius:6px;opacity:0;transition:opacity .2s;pointer-events:none}.toast.on{opacity:.92}
.help{color:var(--mute);font-size:12px;margin:0 0 8px}
.hidden{display:none!important}
@media (max-width:760px){th.hide,td.hide{display:none}}
tr.famh td{background:var(--mute);background:color-mix(in srgb,var(--mute) 18%,transparent);font-weight:600;padding:6px 10px}tr.famh button{margin-left:10px;font-weight:500}
</style></head><body>
<header>
  <h1>Word Review</h1>
  <div class="tabs"><button id="vw" class="on">Words</button><button id="vc">Clips to fix <span id="nclips"></span></button></div>
  <select id="set"><option value="doda">DODa</option><option value="ours">Our data</option></select>
  <input type="search" id="q" placeholder="Search">
  <button id="reload" title="Reload from the files (see other validators' changes)">⟳</button>
  <a href="/quick" style="color:var(--acc);font-weight:600">⚡ Quick review</a>
  <span class="prog" id="prog"></span>
  <div class="bar W">
    <span class="lbl">Filter</span>
    <select id="flabel"><option value="">All labels</option><option>french</option><option>unclear</option><option>hybrid</option></select>
    <select id="fstat"><option value="">All statuses</option><option value="todo" selected>Undecided</option><option value="ok">Validated</option>
      <option value="no">Kept Arabic</option><option value="ed">Edited</option><option value="later">⚑ Later</option><option value="done">Decided (any)</option></select>
    <select id="fint"><option value="">Integrated: any</option><option value="True">Integrated loans</option><option value="False">Not integrated</option></select>
    <select id="fconf"><option value="">Confidence: any</option><option value="lt7">Low (&lt; 0.7)</option><option value="7to9">0.7 – 0.9</option><option value="ge9">High (≥ 0.9)</option></select>
    <select id="faudio"><option value="">Audio: any</option><option value="1">With audio</option><option value="0">No audio</option></select>
    <select id="fclip"><option value="">Clips: any</option><option value="fix">With a corrected clip</option><option value="flag">With a flagged clip</option></select>
    <select id="fsug"><option value="">Suggestion: any</option><option value="ok">Suggested ✓ convert</option><option value="no">Suggested ✗ keep Arabic</option><option value="tr">Looks like a translation (sound &lt; 0.6)</option></select>
    <span class="lbl">min count</span><input type="number" id="fmin" min="1" value="1">
    <span class="lbl">Sort</span>
    <select id="sort">
      <option value="count-d">Count ↓</option><option value="count-a">Count ↑</option>
      <option value="fam-d">Biggest word families first (most forms)</option><option value="famn-d">Families with most occurrences first (total count)</option><option value="fr-a">French word A→Z (groups forms)</option><option value="fr-d">French word Z→A</option><option value="ar-a">Darija word A→Z (no prefix)</option><option value="ar-d">Darija word Z→A</option><option value="word-a">Arabic word A→Z</option><option value="word-d">Arabic word Z→A</option>
      <option value="len-a">Word length ↑</option><option value="len-d">Word length ↓</option>
      <option value="latin-a">Latin A→Z</option><option value="latin-d">Latin Z→A</option>
      <option value="sound-a">Sounds alike ↑ (translations first)</option><option value="conf-a">Confidence ↑</option><option value="conf-d">Confidence ↓</option>
      <option value="label-a">Label</option><option value="status-a">Status</option>
    </select>
  </div>
  <div class="bar W">
    <label><input type="checkbox" id="all"> select page</label>
    <button id="selfilt">Select all filtered</button>
    <button id="selnone" class="b-clr">Clear selection</button>
    <span id="nsel" style="color:var(--mute)"></span>
    <button class="b-ok" id="bok">✓ Validate selected</button>
    <button class="b-no" id="bno">✗ Keep Arabic</button>
    <button class="b-fl" id="blater">⚑ Later</button>
    <button class="b-clr" id="bclr">↺ Undo selected</button>
  </div>
  <div class="bar C hidden">
    <span class="lbl">Show</span>
    <select id="cfilt"><option value="">All clips</option><option value="flag" selected>⚑ Flagged</option><option value="fix">Corrected</option><option value="both">Corrected and still flagged</option></select>
    <select id="csrc"><option value="">All sources</option><option>doda</option><option>recordings</option><option>elicited</option><option>calls</option><option>podcasts</option></select>
  </div>
  <div class="progbar W"><i id="pb"></i></div>
</header>
<main>
<p class="help W">✓ = use the Latin form (edit the box first to save your own form) · ✗ = keep the Arabic word · ⚑ = come back later · ▶ = listen ·
<b>✎</b> = the transcript of a clip is wrong: correct the whole sentence · <b>⚑</b> on a clip = mark it to check later.
Keys on a row (click it): <b>Enter</b> validate, <b>Esc</b> keep Arabic, <b>L</b> later, <b>P</b> play, <b>↓/↑</b> move.</p>
<p class="help C hidden">Clips whose transcript you corrected or flagged. A corrected transcript replaces the original text when
you run <code>apply</code> (the word decisions are applied to it too). Remove the flag when a clip is done.</p>
<table id="tw" class="W"><thead><tr><th style="width:28px"></th><th class="s" data-s="word">Word</th><th class="s" data-s="latin">Latin form</th><th class="s" data-s="status">Status</th><th></th>
<th class="hide s" data-s="label">Label</th><th class="hide s" data-s="count">n</th><th>Audio · sentence → after</th></tr></thead><tbody id="tb"></tbody></table>
<table id="tc" class="C hidden"><thead><tr><th style="width:40px"></th><th>Source</th><th>Transcript</th><th></th></tr></thead><tbody id="tcb"></tbody></table>
<div class="pager W"><button id="prev">‹ Prev</button><span id="pg"></span><button id="next">Next ›</button>
<select id="psize"><option>25</option><option selected>50</option><option>100</option><option>250</option></select></div>
</main><div class="toast" id="toast"></div>
<script>
const $=s=>document.querySelector(s);let W=[],F=[],C=[],page=0,sel=new Set(),view="words",editing=null;
const player=new Audio();let playing=null;
const esc=s=>String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const AR="\\u0621-\\u065F\\u0670-\\u06D3\\u06D5\\u0750-\\u077F\\u08A0-\\u08FF";
function status(w){const d=(w.decision||"").trim().toLowerCase();if(!d)return"todo";if(d==="ok")return"ok";if(d==="no")return"no";if(d==="later")return"later";return"ed"}
function toast(t){const e=$("#toast");e.textContent=t;e.classList.add("on");clearTimeout(e._t);e._t=setTimeout(()=>e.classList.remove("on"),1500)}
function denied(){document.body.innerHTML="<p style='padding:20px'>Access denied: open the full link printed by review_app.py.</p>"}
async function load(keep){const r=await fetch("/api/words?set="+$("#set").value);if(!r.ok)return denied();
 W=await r.json();if(!keep){sel.clear();page=0}await loadClips();filter()}
async function loadClips(){const r=await fetch("/api/clips");if(!r.ok)return denied();C=await r.json();
 const n=C.filter(c=>c.flag).length;$("#nclips").textContent=n?`(${n} ⚑)`:"";if(view==="clips")renderClips()}
function form(w){const d=(w.decision||"").trim(),l=d.toLowerCase();return(!d||["ok","no","later"].includes(l))?(w.latin||""):d}
function splitForm(w){const t=form(w).trim().split(/\s+/);let pre="";while(t.length&&new RegExp("["+AR+"]").test(t[0]))pre+=t.shift();return[pre,t.join(" ")]}
function frStem(w){const s=splitForm(w)[1].toLowerCase().replace(/^(le|la|les)\s+|^l['’]\s*/,"");return s.normalize("NFD").replace(/[\u0300-\u036f]/g,"")||"~"}
function famKey(w){const s=frStem(w);return s==="~"?s:s.replace(/(?<=..)(s|x)$/,"")}
function arStem(w){const p=splitForm(w)[0].replace(/[أإ]/g,"ا"),x=w.word.replace(/[أإ]/g,"ا");return p&&x.startsWith(p)?w.word.slice(p.length):w.word}
function snd(w){const c=parseFloat(w.sound);return isNaN(c)?-1:c}
function conf(w){const c=parseFloat(w.confidence);return isNaN(c)?-1:c}
const CMP={count:(a,b)=>(+a.count)-(+b.count),word:(a,b)=>a.word.localeCompare(b.word,"ar"),fr:(a,b)=>frStem(a).localeCompare(frStem(b),"fr"),ar:(a,b)=>arStem(a).localeCompare(arStem(b),"ar"),len:(a,b)=>a.word.length-b.word.length,
 latin:(a,b)=>(a.latin||"").localeCompare(b.latin||"","fr"),conf:(a,b)=>conf(a)-conf(b),sound:(a,b)=>snd(a)-snd(b),label:(a,b)=>a.label.localeCompare(b.label),
 status:(a,b)=>status(a).localeCompare(status(b))};
function filter(){const l=$("#flabel").value,st=$("#fstat").value,q=$("#q").value.trim().toLowerCase(),it=$("#fint").value,
 cf=$("#fconf").value,au=$("#faudio").value,fc=$("#fclip").value,sg=$("#fsug").value,mn=+$("#fmin").value||1;
 F=W.filter(w=>{const s=status(w),c=conf(w);
  return (!l||w.label===l)&&(!st||(st==="done"?s!=="todo":s===st))&&(!it||w.integrated===it)&&(+w.count>=mn)
   &&(!cf||(cf==="lt7"?c>=0&&c<0.7:cf==="7to9"?c>=0.7&&c<0.9:c>=0.9))&&(!au||(au==="1")===(w.clips.length>0))
   &&(!sg||(sg==="tr"?snd(w)>=0&&snd(w)<0.6:(w.suggest||"")===sg))&&(!fc||w.clips.some(x=>fc==="fix"?x.fixed:x.flag))
   &&(!q||w.word.includes(q)||(w.latin||"").toLowerCase().includes(q)||(w.decision||"").toLowerCase().includes(q))});
 const [k,dir]=$("#sort").value.split("-");
 FS={};FN={};F.forEach(w=>{const t=famKey(w);FS[t]=(FS[t]||0)+1;FN[t]=(FN[t]||0)+(+w.count||0)});
 if(k==="fam"||k==="famn"){const M=k==="fam"?FS:FN,M2=k==="fam"?FN:FS;
  F.sort((a,b)=>M[famKey(b)]-M[famKey(a)]||M2[famKey(b)]-M2[famKey(a)]||famKey(a).localeCompare(famKey(b),"fr")||frStem(a).length-frStem(b).length||(+b.count)-(+a.count))}
 else F.sort((a,b)=>(dir==="d"?-1:1)*CMP[k](a,b)||(+b.count)-(+a.count));render()}
let FS={},FN={};
function grouped(){const k=$("#sort").value.split("-")[0];return k==="fam"||k==="famn"||k==="fr"}
function sentence(word,ex,rep){if(!ex)return"";if(!word)return esc(ex);const re=new RegExp("(^|[^"+AR+"])("+word.replace(/[.*+?^${}()|[\]\\]/g,"\\$&")+")(?=$|[^"+AR+"])","g");
 return esc(ex).replace(re,(m,a,b)=>a+(rep===null?"<mark>"+b+"</mark>":"<b dir=ltr>"+esc(rep)+"</b>"))}
function editorHtml(c){return `<div class="editor" data-c="${esc(c.id)}"><textarea dir="auto" class="etext">${esc(c.fixed||c.text)}</textarea>
 <div class="row"><input type="text" class="enote" placeholder="note (optional)" value="${esc(c.note)}">
 <button class="b-ok esave">Save text</button><button class="b-clr ereset" title="Back to the original transcript">Original</button><button class="b-clr ecancel">Cancel</button></div></div>`}
function clipLine(c,word,s,lat){const txt=c.fixed||c.text,isEd=editing===c.id;
 return `<div class="clip${c.flag?" flagged":""}">
  <button class="play${playing===c.id?" on":""}" data-c="${esc(c.id)}" title="Play (P)">${playing===c.id?"■":"▶"}</button>
  <div class="txt"><div class="ex">${sentence(word,txt,null)} <span class="dur">${c.dur}s</span>
   ${c.fixed?'<span class="badge">corrected</span>':""}${c.flag?'<span class="badge fl">⚑ later</span>':""}</div>
   ${c.fixed?`<div class="orig">${esc(c.text)}</div>`:""}
   ${word&&s!=="no"&&s!=="later"?`<div class="after">${sentence(word,txt,lat)}</div>`:""}
   ${c.note?`<div class="note">📝 ${esc(c.note)}</div>`:""}
   ${isEd?editorHtml(c):""}</div>
  <div style="display:flex;flex-direction:column;gap:3px"><button class="mini cedit" data-c="${esc(c.id)}" title="Correct the transcript">✎</button>
  <button class="mini cflag${c.flag?" on":""}" data-c="${esc(c.id)}" title="${c.flag?"Remove flag":"Flag for later"}">⚑</button></div></div>`}
function render(){const ps=+$("#psize").value,n=Math.max(1,Math.ceil(F.length/ps));page=Math.min(page,n-1);
 const rows=F.slice(page*ps,page*ps+ps);
 let prevFam=null;const g=grouped();
 $("#tb").innerHTML=rows.map(w=>{const s=status(w),lat=s==="ed"?w.decision:w.latin,cls=s==="todo"?"":"st-"+s;
  const fm=famKey(w),n=FS[fm]||0,tot=FN[fm]||0,shown=fm==="~"?"(no Latin form)":frStem(w);
  const head=g&&fm!==prevFam?`<tr class="famh"><td colspan="8">${esc(shown)} · ${n} form${n>1?"s":""} · ${tot}× in the data<button class="selfam" data-f="${esc(fm)}">select family</button></td></tr>`:"";prevFam=fm;
  const tr=snd(w)>=0&&snd(w)<0.6,lab={todo:(w.suggest==="ok"?"<span class=sg>suggest ✓</span>":w.suggest==="no"?"<span class='sg no'>suggest ✗</span>":"—")+(tr?"<br><span class='sg no'>translation?</span>":""),ok:"validated",no:"kept Arabic",ed:"edited",later:"⚑ later"}[s];
  return head+`<tr class="${cls}" data-w="${esc(w.word)}" tabindex="0">
  <td><input type="checkbox" class="ck" ${sel.has(w.word)?"checked":""}></td>
  <td class="ar">${esc(w.word)}</td>
  <td><input class="lat" dir="ltr" value="${esc(lat)}" data-orig="${esc(w.latin)}"></td>
  <td class="st">${lab}</td>
  <td><div class="acts"><button class="b-ok" data-a="ok" title="Validate (Enter)">✓</button><button class="b-no" data-a="no" title="Keep Arabic (Esc)">✗</button><button class="b-fl" data-a="later" title="Later (L)">⚑</button>${s!=="todo"?'<button class="b-clr" data-a="" title="Undo">↺</button>':""}</div></td>
  <td class="hide"><span class="tag">${esc(w.label)}${w.integrated==="True"?" · integrated":""}</span><br><span style="color:var(--mute);font-size:12px">conf ${esc(w.confidence||"–")} · sound ${esc(w.sound||"–")}</span></td>
  <td class="hide">${esc(w.count)}</td>
  <td>${w.clips.length?w.clips.map(c=>clipLine(c,w.word,s,lat)).join(""):`<div class="ex">${sentence(w.word,w.example1,null)}</div>`}</td></tr>`}).join("")
  ||'<tr><td colspan="8" style="text-align:center;color:var(--mute);padding:30px">Nothing here 🎉</td></tr>';
 $("#pg").textContent=`page ${page+1} / ${n} · ${F.length} words`;$("#all").checked=rows.length&&rows.every(w=>sel.has(w.word));
 const d=W.filter(w=>!["todo","later"].includes(status(w))).length,lt=W.filter(w=>status(w)==="later").length;
 $("#prog").textContent=`${d} / ${W.length} decided`+(lt?` · ${lt} ⚑ later`:"");$("#pb").style.width=(100*d/Math.max(1,W.length))+"%";
 $("#nsel").textContent=sel.size?`${sel.size} selected`:""}
function renderClips(){const f=$("#cfilt").value,src=$("#csrc").value,q=$("#q").value.trim().toLowerCase();
 const rows=C.filter(c=>(!f||(f==="flag"?c.flag:f==="fix"?c.fixed:c.fixed&&c.flag))&&(!src||c.source===src)
  &&(!q||c.text.toLowerCase().includes(q)||(c.fixed||"").toLowerCase().includes(q)||(c.note||"").toLowerCase().includes(q)||c.id.includes(q)));
 $("#tcb").innerHTML=rows.map(c=>`<tr><td></td><td><span class="tag">${esc(c.source)}</span><br><span class="dur">${esc(c.id)}</span></td>
  <td>${clipLine(c,null,"no","")}</td><td class="dur">${esc(c.updated||"")}</td></tr>`).join("")
  ||'<tr><td colspan="4" style="text-align:center;color:var(--mute);padding:30px">No clips here</td></tr>';
 $("#prog").textContent=`${C.filter(c=>c.fixed).length} corrected · ${C.filter(c=>c.flag).length} ⚑ flagged`}
function clipById(id){for(const w of W)for(const c of w.clips)if(c.id===id)return c;return C.find(c=>c.id===id)}
async function saveClip(id,body){const r=await fetch("/api/clip",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({id,...body})});
 if(!r.ok){toast("NOT saved");return}const c=await r.json();
 W.forEach(w=>w.clips.forEach(x=>{if(x.id===id)Object.assign(x,c)}));editing=null;await loadClips();
 toast(c.fixed?"transcript saved":c.flag?"flagged for later":"saved");view==="words"?filter():renderClips()}
async function decide(list,focusNext){if(!list.length)return;
 const r=await fetch("/api/decide",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({set:$("#set").value,updates:list})});
 if(!r.ok){toast("NOT saved: access denied");return}const j=await r.json();
 const m=Object.fromEntries(list.map(u=>[u.word,u.decision]));W.forEach(w=>{if(w.word in m)w.decision=m[w.word]});toast(`saved ${j.saved}`);filter();
 if(focusNext!=null){const trs=document.querySelectorAll("#tb tr[data-w]");(trs[Math.min(focusNext,trs.length-1)]||{focus(){}}).focus()}}
function rowDecision(tr,a){const inp=tr.querySelector(".lat"),v=inp.value.trim();if(a==="ok")return v&&v!==inp.dataset.orig?v:"ok";return a}
function rowIndex(tr){return [...document.querySelectorAll("#tb tr[data-w]")].indexOf(tr)}
function play(id){if(playing===id){player.pause();playing=null}else{player.src="/audio/"+encodeURIComponent(id);
 player.play().catch(()=>toast("cannot play this file"));playing=id}
 document.querySelectorAll("button.play").forEach(b=>{const on=b.dataset.c===playing;b.classList.toggle("on",on);b.textContent=on?"■":"▶"})}
player.onended=()=>{playing=null;document.querySelectorAll("button.play.on").forEach(b=>{b.classList.remove("on");b.textContent="▶"})};
function clipClicks(e){const pb=e.target.closest("button.play");if(pb){play(pb.dataset.c);return true}
 const ce=e.target.closest("button.cedit");if(ce){editing=editing===ce.dataset.c?null:ce.dataset.c;view==="words"?render():renderClips();
  const t=document.querySelector(`.editor[data-c="${CSS.escape(ce.dataset.c)}"] textarea`);if(t){t.focus();t.setSelectionRange(t.value.length,t.value.length)}return true}
 const cf=e.target.closest("button.cflag");if(cf){const c=clipById(cf.dataset.c);saveClip(cf.dataset.c,{flag:!(c&&c.flag)});return true}
 const ed=e.target.closest(".editor");if(ed){const id=ed.dataset.c;
  if(e.target.closest(".esave")){saveClip(id,{text:ed.querySelector(".etext").value,note:ed.querySelector(".enote").value});return true}
  if(e.target.closest(".ereset")){ed.querySelector(".etext").value=clipById(id).text;return true}
  if(e.target.closest(".ecancel")){editing=null;view==="words"?render():renderClips();return true}return true}
 return false}
$("#tb").addEventListener("click",e=>{const sf=e.target.closest("button.selfam");
 if(sf){const fm=sf.dataset.f,ws=F.filter(x=>famKey(x)===fm).map(x=>x.word),all=ws.every(x=>sel.has(x));
  ws.forEach(x=>all?sel.delete(x):sel.add(x));render();toast(all?"family unselected":ws.length+" selected: use ✓ / ✗ / ⚑ above");return}
 const tr=e.target.closest("tr[data-w]");if(!tr)return;if(clipClicks(e))return;
 if(e.target.classList.contains("ck")){e.target.checked?sel.add(tr.dataset.w):sel.delete(tr.dataset.w);render();return}
 const b=e.target.closest("button[data-a]");
 if(b){const a=b.dataset.a;if(a==="ok"&&!tr.querySelector(".lat").value.trim()){toast("Latin form is empty: type one or use ✗");return}
  decide([{word:tr.dataset.w,decision:rowDecision(tr,a)}])}});
$("#tcb").addEventListener("click",e=>{clipClicks(e)});
$("#tb").addEventListener("keydown",e=>{const tr=e.target.closest("tr[data-w]");if(!tr)return;
 const inInput=["INPUT","TEXTAREA"].includes(e.target.tagName),inEditor=!!e.target.closest(".editor");if(inEditor)return;
 const next=i=>$("#fstat").value==="todo"?i:i+1;
 if(e.key==="Enter"){e.preventDefault();if(!tr.querySelector(".lat").value.trim()){toast("Latin form is empty");return}
  decide([{word:tr.dataset.w,decision:rowDecision(tr,"ok")}],next(rowIndex(tr)))}
 else if(e.key==="Escape"){e.preventDefault();decide([{word:tr.dataset.w,decision:"no"}],next(rowIndex(tr)))}
 else if(!inInput&&(e.key==="l"||e.key==="L")){decide([{word:tr.dataset.w,decision:"later"}],next(rowIndex(tr)))}
 else if(!inInput&&(e.key==="p"||e.key==="P")){const b=tr.querySelector("button.play");if(b)play(b.dataset.c)}
 else if(!inInput&&e.key==="ArrowDown"){e.preventDefault();nextRow(tr,1).focus()}
 else if(!inInput&&e.key==="ArrowUp"){e.preventDefault();nextRow(tr,-1).focus()}});
function nextRow(tr,d){let t=tr;do{t=d>0?t.nextElementSibling:t.previousElementSibling}while(t&&!t.dataset.w);return t||tr}
function bulk(a){const trs=[...document.querySelectorAll("#tb tr[data-w]")].reduce((o,t)=>(o[t.dataset.w]=t,o),{});
 const list=[...sel].map(w=>{const t=trs[w];if(a==="ok"&&t)return{word:w,decision:rowDecision(t,"ok")};
  if(a==="ok"){const x=W.find(y=>y.word===w);return{word:w,decision:x&&status(x)==="ed"?x.decision:"ok"}}return{word:w,decision:a}});
 if(a==="ok"){const empty=list.filter(u=>u.decision==="ok"&&!(W.find(y=>y.word===u.word).latin||"").trim());
  if(empty.length&&!confirm(empty.length+" selected words have no Latin form and will be skipped. Continue?"))return;
  const skip=new Set(empty.map(u=>u.word));decide(list.filter(u=>!skip.has(u.word)))}else decide(list);sel.clear()}
const need=f=>()=>sel.size?f():toast("select rows first");
$("#bok").onclick=need(()=>bulk("ok"));$("#bno").onclick=need(()=>bulk("no"));$("#blater").onclick=need(()=>bulk("later"));$("#bclr").onclick=need(()=>bulk(""));
$("#all").onchange=e=>{const ps=+$("#psize").value;F.slice(page*ps,page*ps+ps).forEach(w=>e.target.checked?sel.add(w.word):sel.delete(w.word));render()};
$("#selfilt").onclick=()=>{F.forEach(w=>sel.add(w.word));render()};$("#selnone").onclick=()=>{sel.clear();render()};
["#flabel","#fstat","#fint","#fconf","#faudio","#fclip","#fsug","#sort"].forEach(s=>$(s).onchange=()=>{page=0;filter()});
$("#fmin").oninput=()=>{page=0;filter()};$("#q").oninput=()=>{page=0;view==="words"?filter():renderClips()};
["#cfilt","#csrc"].forEach(s=>$(s).onchange=renderClips);
document.querySelectorAll("th.s").forEach(th=>th.onclick=()=>{const k=th.dataset.s,cur=$("#sort").value;
 $("#sort").value=cur===k+"-a"?k+"-d":k+"-a";page=0;filter()});
function setView(v){view=v;editing=null;$("#vw").classList.toggle("on",v==="words");$("#vc").classList.toggle("on",v==="clips");
 document.querySelectorAll(".W").forEach(e=>e.classList.toggle("hidden",v!=="words"));document.querySelectorAll(".C").forEach(e=>e.classList.toggle("hidden",v!=="clips"));
 $("#set").classList.toggle("hidden",v!=="words");v==="words"?filter():loadClips()}
$("#vw").onclick=()=>setView("words");$("#vc").onclick=()=>setView("clips");
$("#set").onchange=()=>load(false);$("#reload").onclick=()=>view==="words"?load(true):loadClips();$("#psize").onchange=render;
$("#prev").onclick=()=>{page=Math.max(0,page-1);render();scrollTo(0,0)};$("#next").onclick=()=>{page++;render();scrollTo(0,0)};
load(false);
</script></body></html>
"""


QUICK = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Quick Review</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2330;--mute:#6b7383;--line:#e2e5eb;--ok:#1f8a4c;--okbg:#e6f5ec;
--no:#b4373b;--nobg:#fbeaea;--acc:#2f5bd3;--accbg:#e8eefc;--fl:#9a3fb5;--flbg:#f6e9fb;--ed:#8a5a00;--edbg:#fff4dc}
@media (prefers-color-scheme:dark){:root{--bg:#14171c;--card:#1c2027;--ink:#e6e8ec;--mute:#9aa2b1;--line:#2c323c;
--okbg:#163323;--nobg:#3a1c1e;--ok:#5bd08b;--no:#f08a8d;--acc:#7c9cff;--accbg:#1f2a44;--fl:#d79bf0;--flbg:#33213d;--ed:#f0c060;--edbg:#3a2e12}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--card);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;flex-direction:column;gap:8px}
.row{display:flex;gap:6px;align-items:center;flex-wrap:wrap}
h1{font-size:16px;margin:0 8px 0 0}
select,input,button{font:inherit;padding:6px 10px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--ink)}
button{cursor:pointer}button:hover{border-color:var(--acc)}
.big{font-weight:600;padding:8px 14px}
.b-acc{background:var(--acc);color:var(--card);border-color:transparent}
.b-ok{background:var(--okbg);color:var(--ok);border-color:transparent}
.b-no{background:var(--nobg);color:var(--no);border-color:transparent}
.b-fl{background:var(--flbg);color:var(--fl);border-color:transparent}
.mute{color:var(--mute);font-size:12px}
.info{margin-left:auto;color:var(--mute)}
a{color:var(--acc)}
main{padding:10px 16px 60px}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line)}
td{padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:middle}
tr.w{cursor:pointer;user-select:none}tr.w:hover{background:var(--accbg)}
tr.w.on{background:var(--accbg);box-shadow:inset 4px 0 0 var(--acc)}
tr.fam td{background:var(--bg);font-size:12px;color:var(--mute);font-weight:600;padding:4px 8px;cursor:pointer}
tr.fam td:hover{color:var(--acc)}
.ar{direction:rtl;font-size:18px;font-family:"Noto Naskh Arabic","Amiri",serif;white-space:nowrap;text-align:right}
.lat{white-space:nowrap}.pill{display:inline-block;unicode-bidi:isolate;font-weight:600;font-size:15px;padding:2px 8px;border-radius:6px;background:var(--okbg);color:var(--ink)}
.sg{font-size:12px;font-weight:700;padding:2px 8px;border-radius:9px;white-space:nowrap}
.sg.ok{background:var(--okbg);color:var(--ok)}.sg.no{background:var(--nobg);color:var(--no)}
.tr{font-size:11px;color:var(--no);display:block}
.ct{font-size:11px;font-weight:700;margin-left:6px;padding:1px 6px;border-radius:8px}.ct.c3{background:var(--okbg);color:var(--ok)}.ct.c2{background:var(--accbg);color:var(--acc)}
.ct.c1{background:var(--edbg);color:var(--ed)}.ct.c0{background:var(--nobg);color:var(--no)}
.why{display:block;font-size:11px;color:var(--mute);max-width:230px;white-space:normal}
.ex{direction:rtl;text-align:right;font-size:13px;color:var(--mute)}
.ex b{color:var(--acc)}.ex mark{background:var(--edbg);color:inherit;border-radius:3px;padding:0 2px}
.play{width:28px;height:28px;border-radius:50%;padding:0;background:var(--accbg);color:var(--acc);border:1px solid var(--line);font-size:11px}
.play.on{background:var(--acc);color:var(--card)}
.toast{position:fixed;bottom:16px;left:50%;transform:translateX(-50%);background:var(--ink);color:var(--bg);padding:8px 14px;border-radius:6px;opacity:0;transition:opacity .2s;pointer-events:none}.toast.on{opacity:.92}
@media (max-width:700px){td.ex-td{display:none}.lat{white-space:normal}select,input[type=search]{max-width:100%;flex:1 1 140px}td{padding:6px 4px}main{padding:8px 8px 60px}td.ck{display:none}.ar{font-size:16px}}
</style></head><body>
<header>
 <div class="row">
  <h1>Quick Review</h1>
  <select id="set"><option value="doda">DODa</option><option value="ours">Our data</option></select>
  <select id="fsug"><option value="">All suggestions</option><option value="ok">Suggested ✓ convert</option><option value="no">Suggested ✗ keep Arabic</option><option value="tr">Looks like a translation</option></select>
  <select id="flabel"><option value="">All labels</option><option>french</option><option>unclear</option><option>hybrid</option></select>
  <select id="fcert"><option value="">Any certainty</option><option value="95">Sure (95–100%)</option><option value="90">90%+</option><option value="70">70%+</option><option value="-70">Unsure (&lt; 70%)</option></select>
  <select id="sort"><option value="cert">Most certain first</option><option value="fam">Biggest families first</option></select>
  <input type="search" id="q" placeholder="Search">
  <a href="/" class="mute">← full review page</a>
  <span class="info" id="info"></span>
 </div>
 <div class="row">
  <button id="sall">Select all</button><button id="sok">Select suggested ✓</button><button id="sno">Select suggested ✗</button><button id="snone">Clear</button>
  <span class="mute" id="nsel"></span>
  <span style="flex:1"></span>
  <button class="big b-acc" id="acc" title="Enter">Accept suggestion</button>
  <button class="b-ok" id="fok">✓ Convert</button><button class="b-no" id="fno">✗ Keep Arabic</button><button class="b-fl" id="flt">⚑ Later</button>
  <button id="undo" title="Undo the last action">↺ Undo</button>
 </div>
 <div class="mute">Click a row to select it · <b>Shift+click</b> selects everything between · <b>Ctrl/⌘+click</b> toggles one row · click a grey family line to select the family ·
 <b>Enter</b> accept suggestion · <b>Ctrl+A</b> select all · <b>Esc</b> clear. Only undecided words are listed: decided ones disappear.</div>
</header>
<main><table><tbody id="tb"></tbody></table></main>
<div class="toast" id="toast"></div>
<script>
const $=s=>document.querySelector(s);let W=[],R=[],sel=new Set(),last=null,undo=null;
const player=new Audio();let playing=null;
const esc=s=>String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const AR="\\u0621-\\u065F\\u0670-\\u06D3\\u06D5\\u0750-\\u077F\\u08A0-\\u08FF";
function toast(t){const e=$("#toast");e.textContent=t;e.classList.add("on");clearTimeout(e._t);e._t=setTimeout(()=>e.classList.remove("on"),1600)}
const todo=w=>!(w.decision||"").trim();
function frStem(w){const t=(w.latin||"").trim().split(/\s+/);while(t.length&&new RegExp("["+AR+"]").test(t[0]))t.shift();
 const s=t.join(" ").toLowerCase().replace(/^(le|la|les)\s+|^l['’]\s*/,"");return s.normalize("NFD").replace(/[̀-ͯ]/g,"")||"~"}
function famKey(w){const s=frStem(w);return s==="~"?s:s.replace(/(?<=..)(s|x)$/,"")}
const snd=w=>{const c=parseFloat(w.sound);return isNaN(c)?-1:c};
const isTr=w=>snd(w)>=0&&snd(w)<0.6;
function sentence(word,ex,rep){if(!ex)return"";const re=new RegExp("(^|[^"+AR+"])("+word.replace(/[.*+?^${}()|[\]\\]/g,"\\$&")+")(?=$|[^"+AR+"])","g");
 return esc(ex).replace(re,(m,a,b)=>a+(rep===null?"<mark>"+b+"</mark>":"<b dir=ltr>"+esc(rep)+"</b>"))}
async function load(){const r=await fetch("/api/words?set="+$("#set").value);
 if(!r.ok){document.body.innerHTML="<p style='padding:20px'>Access denied: open the full link printed by review_app.py.</p>";return}
 W=await r.json();sel.clear();last=null;build()}
const cert=w=>{const c=parseInt(w.certainty);return isNaN(c)?0:c};
function build(){const sg=$("#fsug").value,lb=$("#flabel").value,q=$("#q").value.trim().toLowerCase(),fc=$("#fcert").value,byCert=$("#sort").value==="cert";
 R=W.filter(w=>todo(w)&&(!lb||w.label===lb)&&(!fc||(+fc>0?cert(w)>=+fc:cert(w)<-fc))&&(!sg||(sg==="tr"?isTr(w):w.suggest===sg))
  &&(!q||w.word.includes(q)||(w.latin||"").toLowerCase().includes(q)));
 const FS={},FN={};R.forEach(w=>{const k=famKey(w);FS[k]=(FS[k]||0)+1;FN[k]=(FN[k]||0)+(+w.count||0)});
 R.sort((a,b)=>(byCert?cert(b)-cert(a):0)||FN[famKey(b)]-FN[famKey(a)]||FS[famKey(b)]-FS[famKey(a)]||famKey(a).localeCompare(famKey(b),"fr")||(+b.count)-(+a.count));
 for(const w of [...sel])if(!R.some(x=>x.word===w))sel.delete(w);
 let prev=null;
 $("#tb").innerHTML=R.map((w,i)=>{const k=famKey(w),head=!byCert&&k!==prev&&FS[k]>1?`<tr class="fam" data-f="${esc(k)}"><td colspan="6">${esc(k==="~"?"(no Latin form)":frStem(w))} · ${FS[k]} forms — click to select the family</td></tr>`:"";prev=k;
  const ok=w.suggest==="ok",c=(w.clips||[])[0],txt=c?(c.fixed||c.text):w.example1;
  return head+`<tr class="w${sel.has(w.word)?" on":""}" data-i="${i}">
   <td class="ck" style="width:26px"><input type="checkbox" tabindex="-1" ${sel.has(w.word)?"checked":""}></td>
   <td class="ar">${esc(w.word)}</td>
   <td class="lat">${ok?`<span class="pill" dir="rtl">${esc(w.latin)}</span>`:`<span class="mute">stays Arabic</span>`}</td>
   <td><span class="sg ${ok?"ok":"no"}">${ok?"✓ convert":"✗ keep"}</span><span class="ct c${cert(w)>=95?3:cert(w)>=90?2:cert(w)>=70?1:0}" title="${esc(w.why||"")}">${cert(w)}%</span><span class="why">${esc(w.why||"")}</span></td>
   <td>${c?`<button class="play${playing===c.id?" on":""}" data-c="${esc(c.id)}">${playing===c.id?"■":"▶"}</button>`:""}</td>
   <td class="ex-td"><div class="ex">${sentence(w.word,txt,ok?w.latin:null)}</div></td></tr>`}).join("")
  ||'<tr><td style="text-align:center;color:var(--mute);padding:30px">Nothing left here 🎉</td></tr>';
 info()}
function info(){const left=W.filter(todo).length;$("#info").textContent=`${R.length} shown · ${left} undecided of ${W.length}`;
 $("#nsel").textContent=sel.size?`${sel.size} selected`:"";
 document.querySelectorAll("#tb tr.w").forEach(tr=>{const on=sel.has(R[+tr.dataset.i].word);tr.classList.toggle("on",on);tr.querySelector("input").checked=on})}
function setSel(words,on){words.forEach(w=>on?sel.add(w):sel.delete(w));info()}
$("#tb").addEventListener("mousedown",e=>{if(e.shiftKey)e.preventDefault()});
$("#tb").addEventListener("click",e=>{
 const pb=e.target.closest("button.play");if(pb){play(pb.dataset.c);return}
 const fh=e.target.closest("tr.fam");if(fh){const ws=R.filter(w=>famKey(w)===fh.dataset.f).map(w=>w.word);setSel(ws,!ws.every(w=>sel.has(w)));return}
 const tr=e.target.closest("tr.w");if(!tr)return;const i=+tr.dataset.i,w=R[i].word;
 if(e.shiftKey&&last!==null){const [a,b]=[Math.min(last,i),Math.max(last,i)];setSel(R.slice(a,b+1).map(x=>x.word),true)}
 else setSel([w],!sel.has(w));
 last=i});
function play(id){if(playing===id){player.pause();playing=null}else{player.src="/audio/"+encodeURIComponent(id);player.play().catch(()=>toast("cannot play"));playing=id}
 document.querySelectorAll("button.play").forEach(b=>{const on=b.dataset.c===playing;b.classList.toggle("on",on);b.textContent=on?"■":"▶"})}
player.onended=()=>{playing=null;document.querySelectorAll("button.play.on").forEach(b=>{b.classList.remove("on");b.textContent="▶"})};
async function send(list,label){if(!list.length){toast("select rows first");return}
 const before=list.map(u=>({word:u.word,decision:(W.find(w=>w.word===u.word).decision||"")}));
 const r=await fetch("/api/decide",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({set:$("#set").value,updates:list})});
 if(!r.ok){toast("NOT saved");return}
 const m=Object.fromEntries(list.map(u=>[u.word,u.decision]));W.forEach(w=>{if(w.word in m)w.decision=m[w.word]});
 if(label)undo=before;sel.clear();last=null;build();toast(label||"undone")}
const chosen=()=>R.filter(w=>sel.has(w.word));
function accept(){const L=chosen().map(w=>({word:w.word,decision:w.suggest==="ok"&&(w.latin||"").trim()?"ok":"no"}));
 const n=L.filter(u=>u.decision==="ok").length;send(L,`saved: ${n} converted, ${L.length-n} kept Arabic`)}
function force(d){let L=chosen();if(d==="ok"){const e=L.filter(w=>!(w.latin||"").trim());L=L.filter(w=>(w.latin||"").trim());if(e.length)toast(e.length+" without a Latin form skipped")}
 send(L.map(w=>({word:w.word,decision:d})),`saved ${L.length}: ${{ok:"converted",no:"kept Arabic",later:"later"}[d]}`)}
$("#acc").onclick=accept;$("#fok").onclick=()=>force("ok");$("#fno").onclick=()=>force("no");$("#flt").onclick=()=>force("later");
$("#undo").onclick=()=>{if(!undo){toast("nothing to undo");return}const u=undo;undo=null;send(u,null)};
$("#sall").onclick=()=>setSel(R.map(w=>w.word),true);
$("#sok").onclick=()=>{sel.clear();setSel(R.filter(w=>w.suggest==="ok").map(w=>w.word),true)};
$("#sno").onclick=()=>{sel.clear();setSel(R.filter(w=>w.suggest!=="ok").map(w=>w.word),true)};
$("#snone").onclick=()=>{sel.clear();info()};
document.addEventListener("keydown",e=>{if(["INPUT","SELECT"].includes(e.target.tagName))return;
 if(e.key==="Enter"){e.preventDefault();accept()}
 else if(e.key==="Escape"){sel.clear();info()}
 else if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==="a"){e.preventDefault();setSel(R.map(w=>w.word),true)}});
["#set"].forEach(s=>$(s).onchange=load);["#fsug","#flabel","#fcert","#sort"].forEach(s=>$(s).onchange=()=>{sel.clear();build()});
$("#q").oninput=()=>build();
load();
</script></body></html>
"""


def lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "<this-computer-ip>"


def main():
    global TOKEN
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--network", action="store_true", help="allow other devices on the local network (needs the access key)")
    a = ap.parse_args()
    for s in SOURCES:
        if path(s).exists():
            shutil.copy(path(s), path(s).with_name("review_words.backup.csv"))
    if FIXES.exists():
        shutil.copy(FIXES, FIXES.with_name("clip_corrections.backup.csv"))
    print("Indexing audio clips...")
    index_clips()
    host = "127.0.0.1"
    if a.network:
        TOKEN, host = secrets.token_urlsafe(9), "0.0.0.0"
    try:
        srv = ThreadingHTTPServer((host, a.port), H)
    except OSError as e:
        sys.exit(f"cannot open port {a.port}: {e} (another copy running? use --port)")
    print(f"\nWord review on this computer: http://127.0.0.1:{a.port}/" + (f"?key={TOKEN}" if TOKEN else ""))
    if TOKEN:
        print(f"From other devices on the network:  http://{lan_ip()}:{a.port}/?key={TOKEN}")
        print("Anyone with this link can listen to the clips and change decisions. The key changes at every start.")
    print("Ctrl+C to stop.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
