# X5 Uplift Targeting: whom to send a promo SMS

Uplift modelling on the X5 RetailHero dataset. The goal is not to find clients who are likely to buy, but clients who buy **because** they received the SMS, and to turn that into a contact list that maximises campaign profit in roubles.

## Business problem

A grocery retailer sends promotional SMS to loyalty-card holders. Every message costs money, and many recipients would have bought anyway. A classic response model ranks clients by P(purchase) and therefore spends the budget on loyal clients who do not need a nudge. An uplift model ranks clients by the effect of the message:

uplift(x) = P(buy | SMS, x) - P(buy | no SMS, x)

The output of the project is a decision rule: send the SMS to the top N% of clients by predicted uplift, with N chosen to maximise expected profit.

## Data

X5 RetailHero Uplift Modeling (ODS.ai, 2019), downloaded from the scikit-uplift mirror (`data/download.sh`).

| Table | Rows | Content |
|---|---|---|
| `uplift_train` | 200,039 clients | random treatment flag (SMS sent or not) and target (purchase after the campaign) |
| `clients` | 400,162 | age, gender, card issue date, first bonus redemption date |
| `purchases` | 45.8 M item rows | receipts from 2018-11-21 to 2019-03-18, before the campaign |

The experiment is a randomised controlled trial: 99,981 clients received the SMS, 100,058 did not. Conversion was 63.7% in treatment and 60.3% in control, so the average effect of the SMS is **+3.3 p.p.** The question is whether this effect is concentrated in an identifiable group.

## Approach

1. **Features** (`src/features.py`, 35 features). Receipt-level aggregation of purchase history: frequency, recency, average interval between visits, receipt size statistics, activity in the last 7/14/30/60 days and its trend, number of stores and loyalty to the main store, bonus points earned and spent, time-of-day and weekend shares, card age, age and gender. All purchases precede the campaign, so there is no target leakage.
2. **Models** (`src/models.py`), all on LightGBM with the same hyperparameters:
   - Response model trained on treated clients only, as the classic-targeting baseline;
   - S-learner: one model with the treatment flag as a feature;
   - T-learner: separate models for treatment and control;
   - Class transformation: a single classifier on Z = 1 if (SMS and purchase) or (no SMS and no purchase);
   - X-learner: imputed individual effects, then two second-stage regressors.
3. **Validation** (`src/evaluate.py`). A 30% holdout (60,012 clients) is set aside, stratified by treatment x target. Model selection uses 5-fold stratified cross-validation on the remaining 140,027 clients only. Metrics: Qini AUC (normalised by sklift), uplift AUC, and uplift@k (conversion in treatment minus conversion in control among the top k% by score).
4. **Economics** (`src/economics.py`). The share of clients to contact is chosen on out-of-fold predictions of the development set, then applied once to the holdout. Profit on the holdout is reported with a bootstrap confidence interval (1,000 resamples).

## Results

### Model comparison, 5-fold cross-validation (mean ± std)

| Model | Qini AUC | Uplift AUC | Uplift@10% | Uplift@30% |
|---|---|---|---|---|
| S-learner | **0.0166 ± 0.0032** | **0.0254 ± 0.0046** | 0.122 ± 0.013 | 0.067 ± 0.009 |
| X-learner | 0.0162 ± 0.0034 | 0.0248 ± 0.0050 | **0.127 ± 0.016** | **0.068 ± 0.007** |
| Class transformation | 0.0146 ± 0.0034 | 0.0222 ± 0.0053 | 0.106 ± 0.013 | 0.067 ± 0.009 |
| T-learner | 0.0128 ± 0.0024 | 0.0195 ± 0.0037 | 0.120 ± 0.008 | 0.060 ± 0.008 |
| Response model (not uplift) | -0.0043 ± 0.0017 | -0.0068 ± 0.0027 | 0.012 ± 0.008 | 0.021 ± 0.007 |

The S-learner has the best mean Qini AUC and was selected as the final model. The difference between the S-learner and the X-learner is well within one standard deviation, so the two are practically equivalent on this data.

### Holdout (60,012 clients, never used for selection)

| Model | Qini AUC | Uplift AUC | Uplift@10% | Uplift@30% |
|---|---|---|---|---|
| S-learner | **0.0150** | **0.0227** | **0.127** | **0.068** |
| X-learner | 0.0142 | 0.0214 | 0.124 | 0.064 |
| Class transformation | 0.0117 | 0.0172 | 0.117 | 0.055 |
| T-learner | 0.0108 | 0.0163 | 0.101 | 0.059 |
| Response model (not uplift) | -0.0052 | -0.0081 | 0.005 | 0.018 |

![Qini curves](reports/figures/qini_holdout.png)

Key observations:

- The response model is **worse than random** (negative Qini AUC). Clients most likely to buy are frequent shoppers who buy regardless of the SMS. This is the main argument for uplift modelling over classic propensity targeting.
- In the top 10% by S-learner score the SMS raises conversion by **12.7 p.p.** (44.6% to 57.3%), almost four times the average effect of 3.3 p.p. Below the top 30% the observed effect is 1.3-2.7 p.p.
- No decile shows a negative effect, so on this campaign there is no clear group of clients who react badly to the message.

![Uplift by decile](reports/figures/uplift_by_decile.png)

Who is in the top decile (medians, holdout): 9 receipts over four months versus 17 for other clients, 7.5 days since the last visit versus 4.3, average receipt 264 RUB versus 408, age 58 versus 44. The SMS works best on infrequent shoppers who are drifting away, not on the most active ones. The most important features of the S-learner by gain are the number of receipts in the last 60 and 30 days, total number of receipts and recency.

### Campaign economics

The dataset has no information on margins or SMS prices, so these inputs are **assumptions**, stated explicitly and varied below:

| Parameter | Value | Source |
|---|---|---|
| Revenue from one incremental buyer | 427.3 RUB | mean receipt of the 200,039 campaign clients, `purchases` table |
| Gross margin | 25% | assumption, typical for grocery retail |
| Value of one incremental buyer | 106.8 RUB | revenue x margin, one receipt only (conservative) |
| Cost of one contact | 3 RUB | assumption: SMS plus a share of the offer cost |

Profit for contacting a share s of the base: `s x (observed uplift in the top s x 106.8 - 3)`.

On out-of-fold development predictions the optimal share is **40%**. Applied to the holdout:

| Strategy | SMS per 1 M clients | Observed uplift among contacted | Profit per 1 M clients |
|---|---|---|---|
| Send to everyone | 1,000,000 | 3.3 p.p. | 0.55 M RUB |
| Top 40% by S-learner | 400,000 | 5.5 p.p. | **1.16 M RUB** |

Targeting gives **+0.61 M RUB per 1 M clients** while sending 60% fewer messages. The 95% bootstrap interval of the gain is [-0.06; +1.21] M RUB, and targeting beats mass mailing in 96.4% of resamples. The interval touching zero is an honest consequence of a 60 k holdout and a small average effect: the direction is clear, the exact size is not.

![Profit curve](reports/figures/profit_holdout.png)

### Sensitivity to assumptions

Share chosen on development data, profit measured on the holdout, M RUB per 1 M clients. "Gain" is model targeting minus the better of "send to everyone" and "send to nobody".

| Margin | Contact cost | Share chosen | Model | Everyone | Gain |
|---|---|---|---|---|---|
| 15% | 1 RUB | 50% | 1.00 | 1.13 | -0.13 |
| 15% | 3 RUB | 20% | 0.50 | -0.87 | +0.50 |
| 15% | 5 RUB | 10% | 0.31 | -2.87 | +0.31 |
| 25% | 1 RUB | 100% | 2.55 | 2.55 | 0.00 |
| 25% | 2 RUB | 50% | 1.50 | 1.55 | -0.05 |
| 25% | 3 RUB | 40% | 1.16 | 0.55 | +0.61 |
| 25% | 5 RUB | 20% | 0.83 | -1.45 | +0.83 |
| 35% | 3 RUB | 40% | 2.10 | 1.97 | +0.13 |
| 35% | 5 RUB | 20% | 1.57 | -0.03 | +1.57 |

Full table: `reports/sensitivity.csv`. When a contact is cheap relative to the value of a buyer, mass mailing is already profitable and targeting adds little or nothing. When a contact is expensive, mass mailing loses money while targeting the top 10-20% stays profitable. The value of the model grows with the cost of contact.

## Limitations

- Margin and contact cost are assumptions; the real offer cost (bonus points) is not in the data.
- The value of an incremental buyer counts one receipt and ignores longer-term effects on retention.
- The bootstrap interval resamples holdout clients for fixed models and does not include variance from retraining.
- The dataset covers one campaign; a production rollout would need a new randomised test with a control group.
- Hyperparameters were not tuned; all models share one LightGBM configuration so the comparison is about the uplift approach, not tuning effort.

## Reproduce

```bash
pip install -r requirements.txt
make all     # download data (~620 MB), build features, evaluate models, economics
make test    # unit tests for the profit logic and a synthetic check of the models
```

Runtime on a 4-core machine: features about 1 minute, cross-validation about 1.5 minutes. Feature building needs about 8 GB of RAM.

## Structure

```
data/download.sh          dataset download
src/features.py           client-level features from raw tables
src/models.py             response model, S-, T-, X-learner, class transformation
src/evaluate.py           cross-validation, holdout metrics, feature importance
src/economics.py          profit curve, choice of contact share, bootstrap, sensitivity, figures
reports/                  metrics tables, economics.json, figures
tests/                    unit tests
```

## References

- X5 RetailHero Uplift Modeling competition, ODS.ai, 2019.
- scikit-uplift documentation: https://www.uplift-modeling.com
- Kuenzel S. et al. Metalearners for estimating heterogeneous treatment effects using machine learning. PNAS, 2019.
- Gutierrez P., Gerardy J.-Y. Causal Inference and Uplift Modeling: A Review of the Literature. PMLR, 2017.
