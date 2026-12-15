# EXP-GEN-001: Synthetic Data Predictability & Noise Audit

**Date:** 2026-12-14
**Type:** Investigation only. No file, dataset, generator, production model, API, or saved model was changed. `data/holdout_untouched.csv` was not opened. The hidden variable was never added as a model input. This audit used code inspection, a fresh 60,000-row simulation from the unchanged generator (audit simulation only, not saved as a dataset), and training-only cross-validation.

**Short answer:** The model gets about 64–67% accuracy because the generator itself is noisy and hides one key factor. Even a perfect model that knows the exact generator math can only reach about 63.6% expected accuracy from the five visible features. The current model is already close to that limit. The main limits are (1) a random coin flip for joining, and (2) a hidden engagement factor the model can only partly guess. Model weakness and data size are minor.

---

## 1. Exact generator formulas

Files traced: `src/data/config.py`, `src/data/generate_features.py`, plus `src/models/train.py` and `src/features/preprocessing.py` for the model side. Key inputs: seed, then these steps in order. `n` = number of records.

**Location** — categorical draw.
`location ~ Categorical(P)`, P = [Amritsar .20, Ludhiana .22, Jalandhar .15, Chandigarh .18, Patiala .10, Other .15].

**Course** — categorical draw that depends on location.
`course ~ Categorical(P(course | location))`. Five locations have their own 7-value tables in `config.py` (`course_given_location`). `Other` uses the global course weights [Data Science .20, Python .15, Web .15, AI .18, Full Stack .12, Cloud .10, Cyber .10].

**Source** — categorical draw that depends on course.
`source ~ Categorical(P(source | course))`. Every course has its own 6-value table in `config.py` (`source_given_course`): Instagram, Facebook, Google, Walk-in, Referral, Website. Example, Data Science: Google .25, Referral .22, Instagram .18, Website .17, Facebook .10, Walk-in .08.

**Hidden engagement** (see §2). `engagement ~ Normal(0, 1)` per record. Not stored in the dataset.

**Response time** — log-normal draw that depends on source and engagement.
Median for a record = `60 × source_multiplier × exp(−0.30 × engagement)`, then `response_time ~ LogNormal(mean = log(median), sigma = 0.85)`. Source multipliers: Walk-in 0.17, Referral 0.42, Google 0.58, Website 1.25, Instagram 1.50, Facebook 2.00. The result is rounded to a whole minute and clipped to [1, 10080] (7 days × 24 × 60). In the real data the clip at 10,080 never binds (max ≈ 1,636) and the lower clip never binds (min = 1), so rounding is the only change.

**Follow-up count** — two-stage draw. The stored value counts *replies*, not attempts.
1. Attempts: `attempts ~ Poisson(mean = 4.0 × source_multiplier)`, capped at 8. Multipliers: Facebook 0.80, Instagram 0.90, Walk-in 1.00, Website 1.05, Google 1.25, Referral 1.40. Attempts are **not stored**.
2. Reply chance per attempt: base source probability (Facebook .40, Instagram .45, Website .50, Google .55, Walk-in .65, Referral .70), adjusted by engagement: `logit(reply_p) = logit(base_p) + 0.50 × engagement`, converted back to a probability.
3. `follow_up_count ~ Binomial(attempts, reply_p)`. Only this count is stored. Range 0–8.

**Outcome** — probability, then a random draw (see §3).
```
log_odds = −0.50 − 0.45 × log1p(response_time_minutes / 60) + 0.25 × follow_up_count + 0.40 × engagement
p(join) = 1 / (1 + exp(−log_odds))
joined = [Uniform(0,1) < p(join)]
outcome = "Joined" if joined else "Not Joined"
```

**Model side (for §5):** `enquiry_id` dropped. One-hot for course/source/location, standard scaling for the two numbers, tuned Gradient Boosting (158 trees, depth 3, learning rate 0.0636, subsample 0.82, min leaf 12, min split 18, max features log2, seed 42), sigmoid calibration cv=5. Threshold 0.5 for class labels.

| Part | Distribution / formula | Depends on | Stored? |
|---|---|---|---|
| location | Categorical (weights above) | — | Yes |
| course | Categorical given location | location | Yes |
| source | Categorical given course | course | Yes |
| engagement | Normal(0,1) | — | **No — hidden** |
| attempts | Poisson(4 × source mult.), cap 8 | source | **No — hidden** |
| response time | LogNormal(log median, 0.85) | source, engagement | Yes |
| reply chance | logit(base) + 0.50·engagement | source, engagement | No (internal) |
| follow_up_count | Binomial(attempts, reply_p) | attempts, source, engagement | Yes |
| join probability | logit = −0.50 −0.45·log1p(resp/60) +0.25·follow +0.40·engagement | visible 2 + engagement | No (internal) |
| outcome | Bernoulli(p(join)) via Uniform draw | p(join) | Yes |

Also random but fully visible once drawn: the category draws, the log-normal noise in response time, the Poisson/Binomial noise in follow-ups. Those noises are *inside* the stored features, so the model sees their results.

## 2. Hidden-variable analysis

Only **one** true hidden variable drives behaviour: **engagement**, drawn as Normal(0,1) for each record and used in three places. Two further internal quantities (attempts, and the join probability) are hidden intermediate values, not behaviour drivers.

| Hidden item | How made | Effect on visible features | Effect on outcome | Can model infer it? |
|---|---|---|---|---|
| **Engagement** | Normal(0,1) per record | Faster reply if high (−0.30 in log median); more follow-up replies (reply logit +0.50×eng) | Direct: +0.40×eng in log-odds | **Partly.** Fast reply + many replies hint at high engagement. Posterior SD only falls from 1.00 to 0.90; correlation of best guess with true value ≈ 0.44. Most of it stays unknown. |
| Attempts (follow-up tries) | Poisson by source, cap 8 | Sets the ceiling for follow_up_count | No direct effect; only helps make follow_up_count | **No.** Not needed: the model only needs the stored reply count. |
| Join probability p | Logistic formula above | None (computed after features) | Sets the coin-flip odds for the outcome draw | **Partly.** It can be estimated from visible features (§4), but the engagement part cannot be recovered exactly. |

Variable-by-variable influence of engagement:
- **course:** none. **location:** none. **source:** none. Engagement is drawn after those three, so it cannot change them.
- **response_time_minutes:** high engagement → faster reply (median multiplied by exp(−0.30×eng)).
- **follow_up_count:** high engagement → higher reply chance per attempt → higher count.
- **outcome:** high engagement → direct boost to join odds, *on top of* the faster reply and higher count it already causes. This double path is why response time and follow-ups look predictive: they are symptoms of engagement as well as (for follow-ups) a direct term in the formula.

**Key limit:** because engagement affects the outcome directly (+0.40) and is only weakly visible (posterior SD 0.90 vs prior 1.00), a large part of joining behaviour is hidden from any model that uses only the five features. This is a design property of the generator, not a modelling error.

## 3. Outcome randomness analysis

- **Yes,** joining is decided by a probability, then a random draw: `joined = [Uniform < p(join)]`. This is a Bernoulli draw. The Uniform draw is fresh per record and independent of everything else.
- **How much randomness?** For each record, `p(1−p)` measures the coin-flip uncertainty. Average `p(1−p)` is **0.218** with engagement known, and **0.224** from visible features only. In plain terms: even when the true probability is known exactly, about 22% of the outcome is pure coin flip. Most records sit near the middle: 91% of true probabilities and 95% of visible-feature probabilities lie between 0.2 and 0.8. Very few records are near-certain joins or non-joins.
- **Can two identical students get different outcomes? Yes, in two ways.** (a) Same five features but different hidden engagement → different p, then possibly different draws. (b) Same five features *and* same engagement (same p) → still different outcomes whenever the two Uniform draws fall on opposite sides of p. Case (b) is irreducible randomness: no model, however large or well tuned, can remove it.
- **Exact conditional probability:** for a record with visible features (course, source, location, response r, follow-ups f), the true joining chance is
  `P(join | course, source, location, r, f) = E[ sigmoid(−0.50 −0.45·log1p(r/60) + 0.25·f + 0.40·engagement) | course, source, location, r, f ]`,
  where the expectation is over the *posterior* distribution of engagement given the visible features. Course and location matter only through source (engagement is independent of them, and response/follow-up behaviour depends only on source). Section 4 computes this quantity by numerical integration over an engagement grid. It is exact up to grid and rounding assumptions (see §4 notes).
- **Hidden-variable effect vs pure randomness — kept separate:**
  - *Hidden engagement* moves p up or down (log-odds variance contribution 0.160). Part of it is guessable from fast replies and many follow-up replies (§4: guessing it lifts ROC-AUC from 0.675 to 0.677 only — the guessable part is tiny because response/follow-up noise is large).
  - *Pure coin flip* remains even if engagement were known: oracle accuracy (§4) is only 65.0%.
  - *Feature noise* (log-normal response noise, Poisson/Binomial follow-up noise) blurs the engagement signal in the visible features. Log-odds variance split: follow-ups 0.184, engagement 0.160, response time 0.060 (total 0.611 with intercept fixed). Response time carries the least direct signal; follow-ups carry the most.

## 4. Estimated predictive ceiling

**Method (approximation, by design).** I re-ran the unchanged generator logic on 60,000 fresh audit records (seed 999001, in-memory only), keeping the true engagement to compute reference scores. For the visible-feature ceiling, I computed for each record the posterior distribution of engagement given its source, response time, and follow-up count (numerical integration over a grid, −4 to +4 by 0.1, 81 points), using the exact log-normal likelihood for response time and the exact attempts-then-replies likelihood for follow-ups. The ceiling probability is the posterior average of the outcome sigmoid. Course and location add nothing once source is known, so the ceiling depends only on (source, response time, follow-ups) — the model may still use course/location, but they carry no extra generator information. Assumptions: response rounding and clipping ignored in the likelihood (negligible; see §1); attempts prior from the exact Poisson-cap model. Uncertainty: split the 60,000 records into 5 chunks of 12,000; chunk ROC-AUC ranged 0.671–0.687 and chunk accuracy 0.631–0.644 for the visible-feature ceiling. So the ceiling estimates below are good to about ±0.01 on a 12K test, tighter on 60K.

| Predictor (60,000 fresh records) | ROC-AUC | PR-AUC | Accuracy @0.5 | F1 @0.5 | Brier ↓ | Log loss ↓ |
|---|---:|---:|---:|---:|---:|---:|
| **Visible-feature ceiling** (exact posterior, 5 features only) | **0.677** | **0.622** | **0.636** | 0.546 | 0.224 | 0.638 |
| Engagement known (oracle — not allowed as input) | 0.700 | 0.647 | 0.650 | 0.575 | 0.218 | 0.624 |
| No engagement guess (visible direct terms only⁎) | 0.675 | 0.619 | 0.632 | 0.518 | 0.225 | 0.642 |
| Current model, training OOF (§5) | 0.669 | 0.609 | 0.625 | 0.545 | 0.227 | 0.647 |

⁎ Uses only the visible parts of the outcome formula with engagement set to its prior mean. Shown to isolate how little the engagement guess adds.

**Reading:**
- **Bayes-optimal accuracy from visible features ≈ 63.6%** (expected value of max(p, 1−p) is 0.6346; realised 0.6363 on the simulation). This is the ceiling for *any* model using only the five features, under this generator.
- **Bayes-optimal ROC-AUC ≈ 0.677, PR-AUC ≈ 0.622.** Even knowing engagement exactly only lifts ROC-AUC to 0.700 and accuracy to 65.0%. The coin flip caps everything.
- **Uncertainty:** chunk-to-chunk spread (12K records each) is roughly ±0.008 ROC-AUC and ±0.007 accuracy. The full-60K figures above are tighter (about ±0.004). A single 400-row test draw varies much more (about ±0.03–0.04), which explains why small test sets here swing widely.
- Why an approximation, not a closed form: the posterior over engagement has no simple formula because follow_up_count mixes a Poisson attempt count with a Binomial reply count. Numerical integration is the correct practical route and matches the generator exactly.

## 5. Current model vs ceiling (training data only)

Current model, 5-fold CV on the 1,600 training rows, pooled out-of-fold (uncalibrated pipeline; production adds sigmoid calibration, which does not change ranking): ROC-AUC 0.669, PR-AUC 0.609, accuracy@0.5 0.625, F1 0.545, Brier 0.227, log loss 0.647.

Gap to visible-feature ceiling: ROC-AUC −0.008, PR-AUC −0.013, accuracy −0.011, Brier +0.003, log loss +0.009. F1 already matches the ceiling (0.545 vs 0.546).

**Verdict: the model is not the main limit.** It has learned the known relationships (fast reply helps, more replies help, Referral-type sources help) and sits within about 0.01 of the best any five-feature model can do. A remaining gap of this size is consistent with finite-sample estimation noise at 1,600 training rows. Aggressive tuning might close part of the 0.008 ROC-AUC gap, but it cannot pass 0.677. No broad tuning was done here, per instructions, and no new model is selected.

Evidence the model learned the right structure: permutation importance ranks follow_up_count first (+0.133 ROC-AUC drop), response_time_minutes second (+0.044), then source and location small, course ≈ 0 — matching the generator (follow-ups enter the outcome directly with the largest variance share; course has no outcome path except through source).

## 6. Dataset-size implications (2K / 5K / 10K / 20K)

EXP-DATA-001 already measured this with the exact production configuration. Its 20K runs gave ROC-AUC 0.664 and 0.670, PR-AUC 0.611 in both seeds — at or slightly below the 2K baseline on PR-AUC, level on ROC-AUC. The audit explains why:

- **Better estimation of existing relationships: yes, mildly.** More rows pin down the same splits and probabilities more precisely. This is the only benefit. It shrinks the small gap found in §5 toward zero.
- **More stable performance: yes.** Larger train *and* test sets reduce seed-to-seed swings. In EXP-DATA-001 the two 20K seeds agreed closely, while single-seed 5K/10K results swung widely. Stability improves; the level does not.
- **Additional predictive information: no.** Every record comes from the same formula with the same hidden engagement and the same coin flip. New rows repeat the same signal; they do not reveal engagement or remove outcome randomness. The ceiling in §4 does not move with size.
- **Practical expectation:** accuracy, ROC-AUC, and PR-AUC at 20K should sit near the §4 ceiling (about 0.677 / 0.622 / 63.6%) minus a small estimation gap — not above it. Anyone reporting much higher numbers at 20K has either changed the generator, leaked the outcome or engagement, or drawn a lucky test set.

## 7. Main reasons for limited accuracy (ranked)

1. **Irreducible outcome randomness.** Joining is a Bernoulli draw with average uncertainty p(1−p) ≈ 0.22. Even the oracle that knows engagement tops out near 65% accuracy (§4). This alone explains most of the gap to 100%.
2. **Hidden engagement.** It shifts join odds directly (variance 0.160 of 0.611 total log-odds variance) but is only weakly visible in response time and follow-ups (posterior SD 0.90 vs 1.00; best guess correlates 0.44 with truth). Visible-feature ceiling is 63.6% vs oracle 65.0%.
3. **Noisy visible features.** Response time has large log-normal noise (sigma 0.85) and follow_up_count mixes Poisson attempts with Binomial replies, so both signals about engagement are blurred. Response time's direct outcome effect is also small (variance 0.060).
4. **Small direct effects overall.** The outcome formula's visible terms are modest (−0.45 on log response hours, +0.25 per follow-up). Most true probabilities land between 0.2 and 0.8, so many students are genuinely borderline.
5. **Finite training data (minor).** At 1,600 training rows the model sits about 0.01 ROC-AUC/accuracy below the ceiling. More synthetic rows can close this part only (§6).

Not a cause: label errors (none present), missing values (none in training), or a broken pipeline (preprocessing is fold-fitted; no leakage found in earlier audits).

## 8. Recommendations for realism and predictive usefulness

These are recommendations only. Nothing was changed. Any change needs separate approval, and the holdout rule still applies: new final evaluation would need new untouched data.

1. **Keep the noise; document it.** This generator is honest: a hidden factor plus a coin flip is realistic for lead joining. Recommended accuracy expectations in reports should quote the §4 ceiling (≈64% at 0.5, ROC-AUC ≈0.68) so readers do not expect 80–90%.
2. **If higher accuracy is wanted for teaching/demo purposes,** the honest levers are stronger visible effects (raise follow-up effect, lower sigma, shrink engagement's hidden share) — but that makes the data less realistic and must be labelled as a new generator version, with fresh data and a fresh untouched holdout. Do not silently tune the generator to inflate scores (project rule).
3. **Better: add visible proxies, not the hidden variable.** E.g., a stored "demo attended" or "callback requested" flag would be legitimate new *observed* features if the business story supports them. Adding engagement itself as a feature would be leakage by design and is not recommended.
4. **Use probability quality, not just accuracy.** Brier score and log loss, calibration plots, and ranking metrics (ROC-AUC/PR-AUC) describe this problem better than accuracy at 0.5. The production sigmoid calibration already helps here.
5. **For stable comparisons,** repeat each experiment over several seeds and average, or use largerfresh test sets from the same generator (never the consumed holdout). Single 400-row test scores move by ±0.03–0.04 from luck alone.
6. **Dataset size:** 20K synthetic rows add stability, not accuracy (§6). Prefer 5K–10K with repeated seeds for experiments; reserve compute accordingly. Do not present 20K gains as real-world gains.

## Safeguards followed

- `data/holdout_untouched.csv` never opened. Original datasets untouched.
- Generator, production code, saved model, API: unchanged (read-only).
- Engagement used only inside the audit simulation to estimate ceilings; never added as a model input anywhere.
- No hyperparameter tuning. No new production model selected or trained for production.
- Temporary audit script removed after use. This report is the only new file.
