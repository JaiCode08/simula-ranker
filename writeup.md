# Writeup

## EDA
Before I even bothered chosing the model I did some EDA on the dataset to see what I was even working with. I know that `impressions.csv` and `characters.csv` are can be joined through character_id.

Through EDA I found the following:
- 1000000 rows contain 512673 distinct `id` values, 663477 rows belong to duplicate-ID groups. For model training I did not not use raw id rather each row got a unique id called `impression_row_id`. The results for multiple code block will show `source_id_unique: false`. 
- Of course need to know cardinalities of certain fields to handle cold starts! High cardinality fields are mainly device/ip & id, not necessarily characters. There are no prominent characters used either. Top 10 characters with high CTR do evolve and change out. 

## CTR Prediction
There are a few models I had researched to use but quickly threw them out. Linear regression could work but it cant capture interactions such as banner_pos x device_type x hour type without me manually capturing features and device_ip alone has high # of unique values. Next best bet are decision trees since they can find interactions in categorical datasets + are fast to inference. The direction I wanted to explore were decision trees since they natively work with categorical data + are fast at inference. Few decision tree algos I know are random forest, XGBoost, and CatBoost. XGBoost and random forest were out of the box due to a couple of reasons but the first is that they need one hot/target encoding fields for device_ip which is tedious to do. Random forest definitely was not going to be used as it has independent tree building and does not correct mistakes of previous trees sequentially like XGBoost and CatBoost. CatBoost was the best bet since it does not require one hot/target encoding. It does not require encoding as each row's category average is computed only from rows before in a random permutation. Since it also utilizes oblivious/symmetric trees they are faster at inference and more resistant to overfitting.

I also wanted to explore calibration after fitting to increase model confidence (measured via expected calibratio error ECE).

### Data Split
- **Training**: Before 2014-10-27 12:00 UTC (683,673 rows)
- **Early-stopping/Calibration**: 24-hour window (109,438 rows)
- **Validation**: From 2014-10-28 12:00 onward (206,889 rows)
- **Pre-validation period**: 793,111 rows with zero overlap at boundaries

Primary metrics were log loss (aside from training), AUC, Brier, and ECE. 

### Models Tested
I tested a global prior just to have a basline, a smoothed group prior to measure how far simple cohorts could go, and hashed logistic regression as a scalable high-cardinality baseline. These gave useful steps between predicting one CTR for everything and using boosted trees.

For CatBoost I compared shallow/fast, balanced, and regularized settings instead of doing a large search for a take home. The balanced model (depth 8, learning rate 0.05, L2 5) won with 0.43275 log loss and 0.73292 AUC, although the differences were small.

### Calibration
I tested sigmoid as the simple calibration option and isotonic as the more flexible monotonic option. On the separate calibration window, log loss was 0.417359 raw, 0.416547 with sigmoid, and 0.415565 with isotonic. Isotonic also had the best Brier score, so I selected it before touching final validation.

### Final Result
The final result is isotonic calibration on top of CatBoost evaluated once on the untouched 206,889 validation rows.

| Model | Log loss | AUC | PR-AUC | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| Raw CatBoost | 0.40274 | 0.73736 | 0.35660 | 0.12559 | 0.01449 |
| CatBoost + isotonic | **0.40132** | 0.73706 | 0.34857 | **0.12539** | **0.00429** |

Isotonic reduced log loss from 0.40274 to 0.40132 and ECE from 0.01449 to 0.00429. AUC stayed nearly the same; its small drop comes from isotonic creating tied scores. Since I need reliable click probabilities for ranking, CatBoost + isotonic was my final choice.

### Misc
I also did some ablations to see which fields are actually useful for future use. For character names and desc I used ID-TDF and decomposed them into svd and froze that encoder after fitting. 

## Ranking
I wanted to ranking to be pretty simple to reduce inference time and goes down a filter sequantially.
Consider a set of candidate ads that will go down this ranking.
1. Each candidate will be checked against criteria. Is the ad campagin of candidate ad active? Is there budget left? Does the safety rating of the character match of the ad? If it violates of any of the criteria the candidates are immediately removed.
2. CatBoost inference on remaining ads
3. Adjust score of each ad based on a formula: final_score = pCTR * pacing * fatigue * quality + exploration_bonus

- Pacing is if the spending is behind/ahead of schedule (clip(expected_time_fraction / max(actual_spend_fraction, ε), 0.7, 1.2)) 
- Fatigue is how much the candidate ad has been shown before (everytime its shown, a step function decreases the multiplier)
- Quality is considered but for this take-home I kept as 1. It can be human evaluated. 
- Exploration bonus is based on a formula that considers how much the candidate has already been shown. (min(β / sqrt(candidate_history_count + 1), 0.02)) but it is not used for testing. The dataset does not involve ranking of considering n set of ads, pick the best one. Once we collect some data we can use this.

When near-ties (scores in 0.002 of candidates within each other) it goes down a cascade of rules. Pick the candidate with a lower fatigue, then healthier pacing, etc. 

## Cold start
For cold starts I followed a similar step by step way to handle new characters. 100+ impressions on a character is considered graduation and it goes into the pipeline. 

- 0 impressions: fall back to  hierarchical cohort prior. It uses alpha-smoothed ctr which walks down from most specific to least specific (safety_tier × creator_type × app_category → safety_tier × creator_type → safety_tier → global CTR), stopping at the first level with at least 100 training observations behind it. 
- 1-99 impressions: use CatBoost, but with raw character_id excluded — only metadata (safety tier, creator type, age) and the frozen TF-IDF/SVD text vector feed in. With under 100 impressions, character_id's learned average is basically noise, so it's safer to lean on signals that don't require having seen this exact character before.
- 100+ impressions: use the full model with character_id included. 

In the dataset only 0.25% of rows in the validation split had unseen characters (518) vs 59.9% of unseen device IPs. There's no stable user identity in this data, so 'new user' cold start collapses into 'new device_id/device_ip' cold start. I didn't build a separate path for it since device-level signals (device_type, device_model, connection_type) are available immediately regardless of whether the specific ID has been seen before, so the model never actually needs a 'new user' fallback the way it needs one for new characters. For a new character  safety_tier, creator_type, character age, and the frozen TF-IDF/SVD text embedding of name+description carry signal and for a new device it is device_type, device_model, device_conn_type, plus the always-available context features (app/site category, hour, banner_pos). 

### Results
On the 518 truly cold rows, the cohort fall back results in 0.4618 log loss vs. 0.4679 for flat global CTR. I also compared text-only vs. metadata-only vs. full-model-anyway on that same slice, and text-only came out numerically best (0.4144 vs 0.4189 for the full model) but 518 rows is a small sample with overlapping confidence intervals.   

## Drift
The main drift I noticed was that ctr is around 19.5% for most week then drops to arund 16.5% in the last three days. This is not due to Oct 30 partial day. I ran 6 hour window across every day and the drop in ctr also shows up there (20.41% to 16.55%).

### Shifts:
- Feature mix drift was measured using Jensen-Shannon divergence in the training period. `C14` goes from 0.3939 to 0.593 in Oct 30. The Jaccard index fluctuates from 0.11 and 67 for top characters day to day showing that there are non prominent characters that are popular.
- CTr dropped mostly becuase the same app and site catgories performed worse over time not because the traffix mix changed. Mix changes explain about a 0.8-1.1pp decline while weaker performance within the same categories around 1.6pp
- Recency weighting gave mixed results. A 4-day half-life slightly improved final validation log loss, but lost to equal weighting on 2 of 3 earlier folds. Because the gain was not consistent, equal weighting remains the default and the recency model should be shadow-tested longer.

### Adaptation layer
For the adaptation layer I utitlized some elements of the ranking system, mainly the fatigue/exploration. I tested this in a simulation where I have 3 fake candidate scenario. FOr each scenario the model picks one caidndate, increase that canidate's exposure count, rank the candidate and repeat this 200 time. 
| Policy | Avg. selected pCTR | Repeat-pick rate | Concentration (HHI) | Unique candidates |
|---|---:|---:|---:|---:|
| Baseline (top pCTR) | 0.1757 | 99.5% | 0.3333 | 3 |
| Fatigue + exploration | 0.1739 | 87.2% | 0.2985 | 5 |

Repetiton drop and HHI concentration also drops. I do have a pre-declared guardrail that if rewighing ever drops pctr over 1% then it goes to baseline choice. The caveat is that this is on on made-up scenarios and again the dataset does not have candidate ads --> t- final ad shown.

## Production
I split the 50ms budget into around 8ms for candidate retrieval, 3ms for eligibility, 10ms for feature construction, 12ms for batch inference + calibration, 4ms for ranking, and 13ms for network/request handling.

Cached: character TF-IDF+SVD vectors, candidate metadata/targeting/safety, and the model + calibrator + feature schema loaded once per worker. The serving builder has text fitting removed so it cannot run during a request. Precomputed: historical character/device/app/site frequencies are built offline and only looked up online. Approximated: unseen characters use a cohort CTR average when an exact character estimate does not exist, while isotonic uses a learned step-function mapping for calibrated probability.

If the model fails, I fall back to the cohort prior and then global CTR. If counters fail, I use neutral pacing/fatigue while keeping hard eligibility. The benchmark is warm, local, and in-process with no network, concurrency, or cold start, so it shows the compute fits the budget rather than proving deployed latency.

Diagram visualization in [mermaid](artifacts/production/production-system.mmd) and [image](artifacts/diagrams/production-serving.png)


## Limitations
The data only covers nine days and Oct 30 is partial, so drift conclusions need more history. The logs only contain the displayed ad, not the candidate set, so they cannot causally evaluate the ranking policy. The policy metadata and counterfactual demos are synthetic. The latency benchmark is also local and excludes network time and concurrent traffic.
