# Cluster-Randomized Impact Evaluation | Reproducible Python Sample

**[Open the interactive dashboard](https://ndautukwabala-lab.github.io/africa-infrastructure-intelligence/projects/impact-evaluation/)** · A live browser demo.

**Kwabala Ndautu** · Research code sample originally prepared for a World Bank DECDI Research Assistant application. Independent demonstration; no World Bank affiliation or real household records.

**Question:** Can a cluster-randomized analysis recover the direction and approximate magnitude of a known simulated income effect, while making the sample and inference auditable?

## What the default run shows

| Check | Seed 42 result |
|---|---:|
| Synthetic households before cleaning | 2,400 |
| Households retained | 2,382 |
| Randomization units retained | 60 clusters |
| Adjusted intention-to-treat estimate | 0.0803 log points |
| Cluster-robust 95% confidence interval | [0.0733, 0.0873] |

The estimate comes from a simulated data-generating process, not a real intervention. Treatment is assigned at cluster level, so uncertainty is clustered there as well. The model adjusts for baseline log income, household covariates and stratum. The generator adds 0.08 to the treated growth factor before the log transformation, so it is not exactly an 0.08 log treatment coefficient. Artificial analysis weights are an optional illustration, not survey design weights.

## Reproduce in Python 3.12

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify_simulation.py
python impact_evaluation_simulation_kwabala.py --seed 42 --outdir outputs
```

The code exports a synthetic cleaned panel, codebook, regression table and diagnostic figure. The verification script checks one-to-one household linkage, stable treatment assignment, sample counts and the seed-42 regression. The original simulation is unchanged.

## Interpretation limits

The figure of group means is descriptive; use the adjusted regression for the ITT estimate. This simulation has no designed attrition or noncompliance; the 18 exclusions are cleaning filters, not survey attrition. In a real study, report attrition by arm, validate balance and linkage against the analysis plan and consider randomization inference or small-sample remedies when the trial design warrants them.
