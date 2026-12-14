# Data sources and expected format

`pipeline/01_build_corpus.py` reads every source from `data/`. A missing source is skipped. The business and podcast
recordings of the article are not distributed. To use the pipeline with your own data, follow the formats below.

| Source in the code | Source in the article | Location | Required columns |
|---|---|---|---|
| `doda` | DODa (public) | downloaded automatically | none |
| `recordings` | Recording sessions | `data/raw/recordings/<batch>/*.csv`, audio in `<batch>/audio/<person_id>/` | `person_id`, `transcript`, `audio_file` |
| `elicited` | Prompted recordings | `data/manifests/elicited.csv` | `audio` (path relative to `data/`), `text`, `speaker_id` |
| `calls`, `podcasts` | Telephone calls, podcasts | `data/raw/validator_exports/<VALIDATOR_EXPORT>`, audio in `data/raw/calls/` and `data/raw/podcasts/` | `status`, `file_path`, `filename`, `golden_transcript` |
| `chunker` | not used in the article | `data/raw/chunker_exports/<name>/metadata.csv` | `status`, `file_name`, `transcription`, `source`, `project` |

Only clips with the status `Validated` are used.

## Rules enforced by the split

- Clips that share a speaker, a call agent, a podcast recording or a source file stay in the same part.
- A sentence of four words or more exists in one part only. Copies are removed from training and validation, never from
  the test part.
- `split.csv` is locked by its SHA-256 hash. Every script stops if the file has changed.
- Groups known to be the same person can be merged with `pipeline/data/<corpus>/speaker_links.csv` (columns `key_a`,
  `key_b`) before the split is made.

`10_speaker_sensitivity.py` and `11_equivalence.py` identify the three business test speakers (S1 to S3) by their number
of clips. Adapt `SPEAKER_BY_SIZE` and `SIZE` to your own test set.
