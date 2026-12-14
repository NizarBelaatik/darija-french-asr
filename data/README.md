# Public data

## `doda/doda_split.csv`

One row per clip of the DODa audio dataset used in the study (12,721 of 12,743 rows, the other 22 have no transcript).

| Column | Meaning |
|---|---|
| `doda_index` | Row number in the `train` split of `atlasia/DODa-audio-dataset` |
| `clip_id` | Clip identifier in corpora v7 and v7h |
| `part` | `train`, `val` or `test` |
| `duration` | Seconds |
| `md5` | Hash of the 16 kHz mono 16-bit wav file written by `pipeline/build_public_corpus.py` |
| `text_original` | DODa transcript (column `darija_Arab_new`), used in v7 |
| `text_harmonised` | Transcript used in v7h, with French in Latin script |
| `changed` | `True` if the harmonisation changed the transcript |
| `not_validated` | `True` if the transcript was not validated during the review. These clips were kept |

## `harmonize/doda/word_list.csv`

The reviewed word list in its simplest form: `word` (Arabic script), `decision` (`convert`, `keep` or `defer`),
`latin_form` (the form written in v7h, for converted words) and `count` (occurrences in DODa).

| Decision | Word types |
|---|---|
| Converted to Latin script | 601 |
| Kept in Arabic script | 401 |
| Deferred (not applied) | 23 |

## `harmonize/doda/review_words.csv`

The same decisions in the format read by the scripts, with the proposals of the language models and example sentences
from DODa. In the column `decision`, `ok` accepts the proposed Latin form, `no` keeps the Arabic word, `later` defers it,
and any other value is the form chosen by the annotator.

## `harmonize/clip_corrections.csv`

DODa transcripts corrected while listening (`corrected_text`), and transcripts not validated during the review
(`flag` = 1).
