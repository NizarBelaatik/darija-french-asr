# Aggregate results

These files contain aggregate values only. The predictions on the business and podcast recordings are not distributed
because they contain the transcripts. Business test speakers are named S1 (telephone calls), S2 (prompted recordings) and
S3 (recording session). The source called “prompted recordings” in the article is called `elicited` in the code.

| File | Content | Article |
|---|---|---|
| `corpus_composition.json` | Clips, hours and groups per source and part | Corpus composition |
| `training_runs.json` | Settings, best step and validation history of every run | Runs, Appendix A |
| `v7h/article_numbers.*` | WER with confidence intervals, paired tests, Holm correction, effect of the harmonisation | Main results |
| `v7h/speaker_sensitivity.*` | Speaker-level tests | Appendix B |
| `v7h/equivalence.*` | Equivalence tests (TOST) | Appendix B |
| `v7h/<part>/table_*.csv` | WER, CER, script-aware metrics, latency and error types per system | Results and analysis |
| `v7h/analysis/` | Spelling consistency (73), unseen words (74), repetition loops (75), error profiles (76), adapter rank (65), DODa examples (77) | Analysis, Appendix C |
| `v7/test_guard/` | Models trained on the original transcripts, scored on the v7 references | Adapter rank |

`val` and `test` are the raw outputs. `val_guard` and `test_guard` are the same outputs after the repetition guard.

The statistics quoted in the article come from `article_numbers.json`, `speaker_sensitivity.json` and `equivalence.json`,
where each statistic has its own random seed. The intervals in `table_wer.csv` come from another bootstrap draw and can
differ slightly.
