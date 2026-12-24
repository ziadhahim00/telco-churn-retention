# Telco customer retention: who to contact first

A retention team can only call some of its customers. This project ranks telecom customers by churn risk, cuts the list at the
team's capacity, and describes each customer with a segment, so the team knows **who to contact first** and **what kind of customer
it is**.

![Precision by contact capacity](figures/capacity.png)

## Results

Held-out test: 1,409 customers, 26.5% of whom churned. The model, the segments and the ranking policy were frozen first.

| Team can contact | Contacted customers who churned (Precision) | Churners reached (Recall) | Lift over random | Precision vs lookup table |
|---:|---:|---:|---:|---|
| 5% (70) | 74% | 14% | 2.8x | +1.9 points, inconclusive |
| 10% (141) | 74% | 28% | 2.8x | +3.2 points, inconclusive |
| **20% (282)** | **66%** (60-71%) | **49%** (46-54%) | **2.5x** | **+5.7 points (2.3 to 9.4)** |
| 33% (465) | 56% | 69% | 2.1x | -0.9 points, inconclusive |

- Contacting 20% of customers reaches about half of all churners.
- The comparison is demanding: the lookup table already uses contract, tenure and internet type. The model's advantage was
  confirmed at 20%, the capacity chosen in advance, and not at the other three.
- Segments alone reach 34% of churners at the same capacity. They describe customers well but rank them poorly.

## How it works

```mermaid
flowchart LR
    A[Customer CSV] --> B[Input checks]
    B --> C[Risk model<br/>Logistic Regression]
    B --> D[Segments<br/>K-Means, K=4]
    C --> E[Rank by risk]
    E --> F[Cut at team capacity]
    D -. describes, never reorders .-> F
    F --> G[Contact list CSV]
```

| | Supervised: risk model | Unsupervised: segments |
|---|---|---|
| Question | Who should we contact first? | What kinds of customers do we have? |
| Uses churn to learn | Yes | No |
| Judged by | Precision and recall at capacity | Stability and clear profiles |

The two are never compared on F1 against silhouette. They are compared on one shared task: finding churners with the same number of contacts.

## Quick start

Python 3.13. The trained model is included, so no dataset is needed to score customers.

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e . --no-deps

churn-retention prioritise --input examples/sample_customers.csv --capacity 20% --output contact_list.csv
```

`--capacity` takes a share (`20%`, `0.2`) or a number of contacts (`500`). The output has one row per listed customer:

| priority | customer_id | risk_score | risk_band | segment | segment_name | contact_idea_untested |
|---:|---|---:|---|---|---|---|
| 1 | DEMO-008 | 0.5055 | >=0.50 | SH | Shorter tenure, higher charges | Personal call: technical-support check, then contract options |

The sample customers are invented. Files with missing columns, unknown categories, duplicate ids or contradicting services are
rejected with line numbers. Customers already marked as churned are left out.

## Reproduce the analysis

Download the dataset as described in [data/README.md](data/README.md), then:

```bash
./run_analysis.sh        # cross-validation, final-test check, figures, tests
```

Without the dataset, `pytest` runs the tests that do not need it and skips the rest.

## Repository guide

| Path | Contents |
|---|---|
| [notebooks/telco_churn_retention.ipynb](notebooks/telco_churn_retention.ipynb) | Guided analysis with outputs |
| `src/churn_retention/` | Validation, preprocessing, training, prediction, segmentation, ranking, CLI |
| `analysis/` | Scripts behind every stored result |
| `results/`, `figures/` | Aggregated results only, no customer rows |
| `models/` | Trained model and its manifest |

## Limitations

- The data is a fictional sample and a single snapshot without dates. Scores recognise the profile of customers who recently left. Future
  churn has not been tested.
- The data records no past contacts, so the contact ideas are hypotheses. A randomised trial is needed to show that contacting anyone reduces churn.
- At 20% capacity, 90% of the list comes from one segment. Most churners in the other segments are not reached.
- The risk score is for ranking. It understates risk slightly at the top and is not a calibrated probability.
