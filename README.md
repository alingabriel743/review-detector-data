# Interpretable marker-based detection of AI-generated peer reviews: data and code

Data, marker scores, split identifiers, code and results for *Are we still able to recognize pearls? An interpretable marker-based framework for detecting AI-generated peer reviews*.

## Main files

| File | Content |
| --- | --- |
| `data/corpus_deduplicated.csv` | 3,634 unique reviews (1,634 human, 2,000 AI-generated) of 2,538 manuscripts, with the eight marker scores |
| `data/splits_grouped.csv` | Manuscript group, hold-out partition (2,544 / 1,090) and the fold of each review in the five cross-validation repeats |
| `data/features_cache.csv` | The 7,772 rows collected, before duplicates and entries that are not reviews were removed |
| `data/features_cache_rulebased.csv` | Scores of the deterministic rule-based extractor |
| `data/peerread_review_type.csv` | Entry type of each PeerRead text (official review or other post) |
| `data/recent_reviews_iclr2024.csv`, `data/elife_biomedical_reviews.csv`, `data/egu_geoscience_reviews.csv` | External human reviews |
| `data/polished_reviews.csv` | Human reviews before and after grammar-only polishing |

## Code and results

`src/data_loader.py`, `src/feature_extractor.py` and `src/cross_validation/` contain the scripts used to collect, polish and score the reviews.

Run the scripts from `src/experiments/` (`run_all.sh` gives the order). Results are written to `outputs/experiments/`.

| Script | Topic |
| --- | --- |
| `e01`, `e02` | Grouped cross-validation, hold-out, statistical tests, calibration, prevalence |
| `e03`, `e03b`, `e16`, `e16b` | Unseen generators and generation strategies |
| `e04`, `e11`, `e15` | Marker ablation, text baselines, zero-shot detectors, DistilBERT |
| `e05`, `e06` | Marker space, length and truncation |
| `e07` | External and polished reviews with text baselines and rule-based markers |
| `e09` | Semantic evidence retrieval |
| `e12`, `e13`, `e13b` | Agreement between extractors |
| `e14` | Alert rules |

Run the scripts in `new_strategies/` from that folder.

| File | Topic |
| --- | --- |
| `gen_*.jsonl`, `gen_scores.jsonl` | 567 scored new AI-generated reviews of 100 ICLR 2017 manuscripts and their marker scores (569 texts, two of which were not scored) |
| `a_*.py`, `adapt_*.json`, `db_matched.*` | Detection before and after adding examples of the new strategies |
| `mix_*` | 300 reviews combining human and AI-generated passages |
| `ext.py`, `external_items.csv`, `batch1.jsonl`, `polish129.py` | LLM-based markers on external and polished reviews |
| `retest.*`, `full.*` | Repeated scoring and scoring of complete texts |

`papers.json` lists only identifiers and titles. To generate reviews again, the text of the manuscripts must be taken from PeerRead.

## Sources

Human reviews: [PeerRead](https://github.com/allenai/PeerRead). Neutral AI-generated reviews: [Gen-Review](https://doi.org/10.7910/DVN/PYDPEZ) (CC BY 4.0). External reviews: OpenReview, eLife and the European Geosciences Union.

The predictions are screening signals and must not be used as evidence of authorship or misconduct.
