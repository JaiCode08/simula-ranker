# Results

## 1. Data and EDA

Before choosing a model I first looked at what was actually in the data. There are 1000000 impressions with 27 columns and 5000 characters with 7 columns. Every impression joins to a character, targets are binary, timestamps parse as UTC, character ages are nonnegative, and there are no missing values. The data has 222 hourly buckets from 2014-10-21 00:00 through 2014-10-30 05:00 UTC. October 30 is only a partial day with six hours. Overall CTR is 18.0432% (18.04% rounded), daily CTR ranges from 16.54% to 19.55%, and hourly CTR ranges from 16.79% to 19.72%. The hourly high is 15:00 UTC and the low is 09:00 UTC. CTR by turn is almost flat at 17.90% to 18.16%. It is also flat by session length through 100 messages, although the 232 sessions above 100 messages have 13.36% CTR. [Source impressions](dataset/impressions.csv) · [source characters](dataset/characters.csv) · [prepared evidence](artifacts/tables/prepared_impressions.parquet) · [prepared schema](artifacts/tables/prepared_schema.csv) · [validation audit](artifacts/tables/data_validation.json)

One problem I found was that the source `id` is not unique. There are 512673 distinct IDs across 1000000 rows, 663477 rows belong to duplicate-ID groups, and one ID appears up to 19 times. I did not drop these rows because the outcomes look valid and it would break the million-row invariant. Instead I kept the source ID, gave every row a deterministic `impression_row_id` for joins, and recorded `source_id_unique: false`. I would still ask the data producer why this happens.

The highest-cardinality fields are `device_ip` at 547281, `device_id` at 152539, `device_model` at 5174, `character_id` at 4997, `app_id` at 3139, `site_domain` at 2904, `site_id` at 2663, and `C14` at 2133. Character traffic is fairly spread out. The top 10 characters make up 1.37% of traffic, the top 1% make up 6.30%, and only 52 characters have five or fewer impressions. Median character age is 147.4 days and 0.53% of impressions have age at most one day. CTR by age bucket ranges from 17.27% for 3 to 7 days to 18.38% for at most one day. Daily top-10 character overlap has a Jaccard range of 0.11 to 0.67, while daily top-10 share is only 1.45% to 2.25%. Most complete days still have over 4300 characters. I also saw `C1=1002` and `device_type=0` rise together on October 27 while `C1=1005` falls. Site category `50e219e0` and the app-category mix move sharply during the partial October 30 window. [Feature audit](artifacts/tables/feature_missing_unseen_rates.csv) · [prepared evidence](artifacts/tables/prepared_impressions.parquet) · [character drift](artifacts/drift/tables/character_mix_over_time.csv) · [traffic drift](artifacts/drift/tables/traffic_mix_drift.csv)

## 2. CTR prediction

### Split and features

I used a chronological split instead of a random split so future IDs could not leak backward. Training ends before 2014-10-27 12:00 UTC with 683673 rows. The next 24 hours are used for early stopping and calibration with 109438 rows. Untouched validation starts at 2014-10-28 12:00 with 206889 rows. The full pre-validation period has 793111 rows and none of the boundaries overlap. [Split data](artifacts/ctr-pred/metrics/time_splits.json) · [split timeline](artifacts/ctr-pred/figures/split_timeline.png)

The production-safe features include the categorical site, app, device, banner, and C-fields; UTC hour, weekday, elapsed time, and cyclical time; character ID, safety, creator, age, text lengths, and 32-dimensional word/character TF-IDF plus SVD; current, log, and bucketed conversation turn; and historical frequencies for character, device, IP, app, site, C14, app-character, and site-character. I cut `session_msg_count` because it might be the final session length, `num_interactions` because its snapshot time is unknown, and all target CTR encodings made on the full data. Frequencies are fit only on the training window and unseen values become zero. The text vocabulary and SVD are also training-only and frozen. [Feature-availability audit](artifacts/tables/feature_availability.csv)

### Models tested

I used global CTR as the simplest baseline, then an `app_category × site_category × banner_pos` smoothed hierarchy to see how far basic cohorts could go. Its `alpha=25` was selected from 25, 100, and 500 on a historical fold. Hashed logistic regression gave me a scalable baseline for the high-cardinality fields before moving to CatBoost. [Prior selection](artifacts/ctr-pred/metrics/group_prior_alpha_selection.csv)

For CatBoost I compared three setups that test a clear bias-variance tradeoff: shallow/fast, balanced, and more regularized. I tested them on the latest 250000 training rows and first 60000 calibration rows:

| Configuration | Depth | Learning rate | L2 | Log loss | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Shallow/fast | 6 | 0.10 | 5 | 0.43315 | 0.73101 |
| Balanced | 8 | 0.05 | 5 | **0.43275** | **0.73292** |
| Regularized | 8 | 0.03 | 10 | 0.43386 | 0.73092 |

The differences were small, but balanced won and became the selected setup. [Selection metrics](artifacts/ctr-pred/metrics/catboost_model_selection.csv)

| Model | Log loss | ROC-AUC | PR-AUC | Brier | ECE-15 |
|---|---:|---:|---:|---:|---:|
| Global prior | 0.45407 | 0.50000 | 0.16836 | 0.14025 | 0.01522 |
| Smoothed group prior | 0.43997 | 0.61680 | 0.22198 | 0.13637 | 0.00599 |
| Hashed logistic | 0.42681 | 0.71526 | 0.33601 | 0.13079 | 0.05165 |
| CatBoost, raw | 0.40274 | **0.73736** | **0.35660** | 0.12559 | 0.01449 |
| CatBoost, isotonic calibrated | **0.40132** | 0.73706 | 0.34857 | **0.12539** | **0.00429** |

I compared sigmoid and isotonic calibration on the separate calibration day. Isotonic had better log loss, 0.41557 instead of 0.41655, and better Brier, 0.13105 instead of 0.13138, so the predeclared rule selected it. The final CatBoost plus isotonic result is 0.40132 log loss, 0.73706 AUC, 0.34857 PR-AUC, 0.12539 Brier, and 0.00429 ECE. Its flat steps create tied predictions, which explains the small AUC and PR-AUC drop from raw CatBoost. [Model metrics](artifacts/ctr-pred/metrics/model_metrics.csv) · [calibration metrics](artifacts/ctr-pred/metrics/calibration_metrics.csv) · [model comparison](artifacts/ctr-pred/figures/model_comparison_logloss.png) · [calibration before/after](artifacts/ctr-pred/figures/calibration_before_after.png) · [prediction receipts](artifacts/predictions/validation_predictions.parquet)

### Ablations and slices

| Variant | Log loss | ROC-AUC |
|---|---:|---:|
| Core ad-tech fields | 0.41191 | 0.71300 |
| Core + character ID | 0.41058 | 0.71731 |
| Core + structured character metadata | 0.40524 | 0.73049 |
| Core + character text | 0.40377 | 0.73416 |
| Core + conversation features | 0.41230 | 0.71349 |
| Production-safe full | 0.40274 | 0.73736 |
| Full without device IP | **0.40245** | 0.73690 |
| Full without device ID | 0.40254 | 0.73690 |
| Full with diagnostic fields | 0.40237 | 0.73720 |

The main takeaway from the ablations is that character metadata and text add more than the raw character ID, while conversation features barely help. I still excluded the diagnostic fields because of their leakage risk. Removing IP is slightly better and removing device ID is competitive, but the saved primary model keeps the predeclared full feature definition. I would only promote the no-IP version if it kept winning over repeated windows. [Ablation metrics](artifacts/ctr-pred/metrics/ablation_metrics.csv) · [ablation figure](artifacts/ctr-pred/figures/ablation_logloss.png)

| Slice | Rows | Log loss | ROC-AUC |
|---|---:|---:|---:|
| All | 206889 | 0.40132 | 0.73706 |
| Unseen character | 518 | 0.41647 | 0.73845 |
| Unseen device ID | 35760 | 0.37435 | 0.72137 |
| Unseen device IP | 122378 | 0.40473 | 0.73608 |
| Character age 0–1 day | 978 | 0.41492 | 0.74436 |
| Early turn (1–3) | 95630 | 0.39985 | 0.73816 |
| Late turn (11+) | 40979 | 0.40334 | 0.73384 |
| High-volume character | 149999 | 0.40024 | 0.73789 |
| Low-volume character | 56890 | 0.40417 | 0.73489 |

Daily validation log loss is 0.38905 on the partial October 28 window, 0.41072 on October 29, and 0.40105 on the partial October 30 window. [Slice metrics](artifacts/ctr-pred/metrics/slice_metrics.csv) · [cold-start slice figure](artifacts/ctr-pred/figures/cold_start_slice_metrics.png) · [daily figure](artifacts/ctr-pred/figures/daily_validation_metrics.png)

## 3. Cold start

I first measured what “new” actually means in this data:

| Slice | Impressions | Traffic share | CTR |
|---|---:|---:|---:|
| Unseen character | 518 | 0.25% | 17.76% |
| Unseen device ID | 35760 | 17.28% | 14.54% |
| Unseen device IP | 122378 | 59.15% | 17.02% |
| Unseen app | 803 | 0.39% | 8.59% |
| Unseen site | 598 | 0.29% | 8.53% |

An unseen IP does not necessarily mean a new user, and the data has no stable user ID. Unseen-character log loss is 0.0151 worse than the 0.4013 overall result, but AUC is basically unchanged at 0.7385 versus 0.7371 overall. Unseen-device AUC drops 0.0157 to 0.7214, although its 0.3743 loss is helped by its lower CTR. Unseen-IP AUC is 0.7361 and its performance stays close to overall. I did not think this justified separate device models. [Cold slices](artifacts/cold-start/tables/cold_start_slices.csv)

| Model on unseen characters | Log loss | ROC-AUC |
|---|---:|---:|
| Text only | 0.4144 | 0.7513 |
| Structured metadata only | 0.4172 | 0.7390 |
| No character signals | 0.4176 | 0.7305 |
| Full CatBoost with character ID | 0.4189 | 0.7386 |
| Metadata + text, no character ID | 0.4191 | 0.7357 |

Text-only is numerically best, but this slice has only 518 rows and the 95% bootstrap intervals overlap, so I would not claim it is truly better. [Cold-start metrics](artifacts/cold-start/metrics/character_cold_start_metrics.csv)

I used three routes based on how much character history exists. At zero impressions, the model falls back to an alpha-smoothed training-only cohort prior. It walks from safety tier × creator type × app category, to safety × creator, to safety, and finally global CTR, stopping at the first cohort with at least 100 rows. Its loss is 0.4618 versus 0.4679 for global CTR, so this is a safety fallback and not a replacement model. Characters with 1 to 99 impressions use metadata/text CatBoost without raw character ID. Characters at 100 or more use the calibrated primary model with history. This sends 518 validation rows to the prior, 28009 to metadata/text, and 178362 to the primary model. At the exact 100-impression rule, 1937 of 4971 historical characters, or 38.97%, graduate and cover 86.21% of validation traffic. I treated 100 as an operational cutoff rather than an optimized Bayesian threshold; the evaluated buckets are 0, 1 to 20, 21 to 99, and 100+. [Route summary](artifacts/cold-start/tables/fallback_route_summary.csv) · [graduation](artifacts/cold-start/tables/graduation_summary.csv) · [route receipts](artifacts/cold-start/predictions/cold_start_routes.parquet)

## 4. Candidate ranking

I kept ranking as a simple sequence. First, remove anything that fails hard eligibility. Then run one batched CatBoost call and isotonic calibration on what remains. The final score is:

```text
final_score = pctr × pacing_multiplier × fatigue_multiplier × quality_multiplier
              + exploration_bonus
```

Pacing is `expected_time_fraction / max(actual_spend_fraction, epsilon)` clipped to [0.7, 1.2]. Fatigue takes the maximum of three optional 24-hour counters and uses multipliers 1.00, 0.95, 0.85, 0.70, and 0.50. Exploration is `beta / sqrt(candidate_history_count + 1)`, capped at 0.02, off by default, and assigned deterministically from the request/candidate hash. Quality is included as a deliberate stub. It is clipped to [0.8, 1.1], stays at a neutral 1.0 when authoritative metadata do not exist, and is marked simulated in the reason codes. Ineligible candidates never reach inference or exploration. [Ranking policy](artifacts/models/ranking_config.json)

| Character tier | Allowed ad tiers |
|---|---|
| SFW | SFW |
| Suggestive | SFW, suggestive |
| Mature | SFW, suggestive, mature |

I filter inactive campaigns, exhausted budgets, targeting mismatches, incompatible or missing safety, blocked advertisers, and invalid size/banner combinations. Safety must come from explicit metadata and missing safety fails closed. If scores are within 0.002, the tie-break order is lower fatigue, healthier pacing, lower exposure, higher uncertainty-adjusted estimate, and finally candidate ID. Ranking is deterministic when exploration is off.

| Example | Eligible | Excluded | Winner | Winner pCTR | Winner final score |
|---|---:|---:|---|---:|---:|
| SFW official, early turn | 3 | 7 | `example_1_candidate_08` | 0.26753 | 0.18232 |
| Mature community, late turn | 5 | 5 | `example_2_candidate_08` | 0.16982 | 0.11573 |
| Unseen character with text/metadata | 4 | 6 | `example_3_candidate_06` | 0.08941 | 0.07223 |

These are three synthetic 10-candidate opportunities built from real feature bundles. Eligible rows keep every score component and reason, while excluded rows keep their filter reasons. [Example 1](artifacts/candidate-ranking/tables/example_ranking_1.csv) · [example 2](artifacts/candidate-ranking/tables/example_ranking_2.csv) · [example 3](artifacts/candidate-ranking/tables/example_ranking_3.csv) · [contexts](artifacts/candidate-ranking/tables/example_contexts.json)

## 5. Drift and adaptation

Pre-validation CTR is 18.36% compared with 16.84% afterward, which is a 1.52-point drop. Looking only at common hours 00 to 05 UTC, CTR falls from 20.41% on October 26 to 19.86%, 18.48%, 17.55%, and 16.55% on October 30. This shows the result is not just caused by the last day being partial. `C14` JS divergence rises from 0.393 to 0.593 bits from October 28 to 30 and its unseen rate rises from 11.43% to 56.85%. Character divergence rises from 0.027 to 0.085. Starting October 26, none of each day's top 10 characters overlap the training top 10, although those characters only make up about 1.6% to 2.2% of traffic. App/site divergence is modest on October 28 and 29, then reaches about 0.064 bits on partial October 30. Device-type divergence stays under 0.001 bits. [Daily/common-hour CTR](artifacts/drift/tables/daily_ctr_common_hours.csv) · [mix table](artifacts/drift/tables/traffic_mix_drift.csv)

I also separated traffic-mix change from performance change within the same cohorts. Each feature is evaluated separately, so the correlated effects should not be added together. Across October 28 to 30, the average total change from training is -1.57 points. If training rates are fixed, app-category mix explains -0.81 points and site-category mix explains -1.05 points. Banner position, device type, and safety-tier mix are close to zero, while their within-cohort effects are around -1.55 to -1.60 points. Averaging all five decompositions still leaves the within-cohort movement larger than the mix movement. This means CTR mostly fell because the same categories performed worse, not only because different traffic showed up. [Decomposition](artifacts/drift/tables/ctr_drift_decomposition.csv)

For adaptation I tested 2, 4, and 7-day half-lives on three forward folds. Four days had the best mean log loss at 0.431516, but the fold result was unstable. It was worse than equal weighting on fold 1, 0.441402 versus 0.441241, better on fold 2, 0.435288 versus 0.435932, and worse again on fold 3, 0.417857 versus 0.417359.

| Strategy | Log loss | ROC-AUC | Brier | ECE-15 |
|---|---:|---:|---:|---:|
| Equal weight | 0.402458 | 0.737538 | 0.125453 | 0.014279 |
| Four-day half-life | 0.402033 | 0.738016 | 0.125339 | 0.014129 |

Only the sample weights change. Features, full history, trees, and folds remain the same, and validation labels do not control early stopping. Four-day recency wins on final validation but loses two of the three earlier folds. Because the gain is not consistent, equal weighting stays as the default and I would shadow-test four-day weighting longer. [Fold/final metrics](artifacts/drift/metrics/adaptation_metrics.csv) · final predictions: [equal weight](artifacts/drift/predictions/adaptation_final_equal_weight.parquet), [four-day recency](artifacts/drift/predictions/adaptation_final_recency_4d.parquet), and [comparison](artifacts/drift/predictions/adaptation_final_validation.parquet)

I tested fatigue and exploration by repeating each of the three ranking contexts 200 times, giving 600 selections total. A cumulative guardrail falls back to baseline whenever adaptive choices would lower average selected pCTR by more than 1%.

| Policy | Average selected pCTR | Repeated-selection share | Exposure HHI | Unique candidates |
|---|---:|---:|---:|---:|
| Baseline pCTR | 0.175587 | 99.50% | 0.3333 | 3 |
| Fatigue + exploration | 0.173853 | 87.17% | 0.2982 | 5 |

Repetition drops 12.33 points and concentration drops 10.55%, while modeled pCTR drops 0.987% and just stays inside the guardrail. The guardrail matters because fatigue can be expensive when candidate score gaps are large. [Simulation metrics](artifacts/drift/metrics/exploration_fatigue_metrics.csv)

## 6. Serving

The serving path validates the context, gets cached candidates, batch-fetches allowed spend and exposure counters, filters eligibility, builds one cached feature batch, runs one in-memory CatBoost call plus calibration, applies the bounded ranking adjustments, sorts deterministically, and returns the winner. It also creates a full decision event with the candidate set, eligibility reasons, raw and calibrated pCTR, adjustments, final choice, deterministic propensity meaning, dependency status, outcome keys, and all model, feature, calibration, and policy versions.

| Component | p99 budget |
|---|---:|
| Candidate retrieval | 8 ms |
| Eligibility filtering | 3 ms |
| Feature lookup and construction | 10 ms |
| Batch inference and calibration | 12 ms |
| Ranking adjustments and sorting | 4 ms |
| Request handling and network reserve | 13 ms |
| Total | 50 ms |

[Latency budget](artifacts/production/tables/latency_budget.csv)

| Candidates | Median | p95 | p99 | Single-worker mean throughput |
|---:|---:|---:|---:|---:|
| 10 | 20.48 ms | 22.12 ms | 22.62 ms | 48.6 req/s |
| 50 | 26.09 ms | 27.52 ms | 27.97 ms | 38.3 req/s |
| 100 | 33.18 ms | 36.08 ms | 36.82 ms | 30.0 req/s |

The warm in-process benchmark uses 10 warmups and 75 measured requests for each size. It includes eligibility, feature work, inference, calibration, ranking, and decision-log JSON. Every size is under 50 ms and 100 candidates leave about 13.18 ms. This is not deployed p99 evidence because it leaves out real retrieval and networking, remote counters, queueing, contention, cold starts, and container throttling. [Benchmark](artifacts/metrics/inference_benchmark.csv) · [latency runs](artifacts/production/tables/inference_benchmark_runs.csv)

Character publication or model-build time precomputes safety, creator, creation/age bucket, the frozen 32-D text vector, and cold-start cohort. The retrieval store holds candidate C-fields, targeting, active status, authoritative safety, and advertiser/campaign IDs. The counter store uses batched multi-get and is not allowed to overwrite static or safety fields. [Cache/precompute inventory](artifacts/production/tables/cache_precompute_inventory.csv) The online bundle is about 61.0 MiB. `feature_builder_serving.pkl` leaves out TF-IDF/SVD, known characters use stored vectors, and unknown characters get zeros until publication processing. Versions are `ctr-catboost-1`, `production-safe-full-1`, `isotonic-1`, and `bounded-policy-1`. Package members are SHA-256 hashed so loading, smoke testing, gradual traffic shift, and rollback can be atomic. [Manifest](artifacts/models/serving_manifest.json)

| Failure | Serving behavior |
|---|---|
| Model/inference unavailable | Smoothed app → app/site → app/site/banner prior, then global CTR |
| Character metadata incomplete | Unknown text/creator tokens and zero vector; explicit safety required |
| Counter store unavailable | Drop stale dynamic counters; neutral pacing/fatigue; retain eligibility |
| All candidates filtered | Configured house ad or explicit no-ad |
| Character/ad safety missing | Fail closed |

Logs should be queued asynchronously with backpressure and bounded buffering. Safety audits must be retained, remote services should be colocated and timed out, and deployment still needs load tests for multiple workers, dependency failures, reloads, and resident memory. [Fallback matrix](artifacts/production/tables/fallback_matrix.csv) · [sample log](artifacts/production/tables/sample_decision_log.json)

## Scope, limitations, and reproduction

The data covers only nine days and the last day is partial. The unseen-character slice has 518 rows and the age-at-most-one-day slice has 978, so those estimates are noisy. Calibration, no-IP, and recency choices should all be checked on more windows. The model comparison tested a focused set of hypotheses rather than proving a global optimum.

The logs only show displayed ads. They do not contain full candidate sets, propensities, authoritative business counters, or dependable user-candidate histories. Because of that, the ranking, fatigue, and exploration examples test mechanics and guardrails, not causal CTR or satisfaction lift. The fields are anonymized and the drift decomposition is descriptive. Isotonic ties may matter downstream. I chose TF-IDF/SVD so character text could provide a frozen, inspectable representation that still works for unseen characters.

Run the stage scripts listed in [README.md](README.md) in the Python 3.14 `simula` environment, then run their verification scripts. The shared prediction receipts are [baseline](artifacts/predictions/baseline_validation.parquet), [calibrated validation](artifacts/predictions/validation_predictions.parquet), and [cold-start routes](artifacts/cold-start/predictions/cold_start_routes.parquet). Shared serving models stay under [`artifacts/models/`](artifacts/models/).
