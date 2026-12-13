"""Check the default simulated research run without writing household records."""
import math
from impact_evaluation_simulation_kwabala import (
    DEFAULT_SEED, generate_synthetic_household_data, clean_and_engineer, run_itt_regression,
)


def main():
    base, end = generate_synthetic_household_data(seed=DEFAULT_SEED)
    assert len(base) == len(end) == 2400
    assert base.household_id.is_unique and end.household_id.is_unique
    match = base.merge(end, on="household_id", validate="one_to_one", suffixes=("_b", "_e"))
    assert len(match) == len(base)
    assert (match.cluster_id_b == match.cluster_id_e).all()
    assert (match.treatment_cluster_b == match.treatment_cluster_e).all()

    data = clean_and_engineer(base, end)
    assert len(data) == 2382 and data.cluster_id.nunique() == 60
    assert data.groupby("cluster_id").treated.nunique().max() == 1
    assert set(data.treated.unique()) == {0, 1}
    assert data.log_base_inc.map(math.isfinite).all()
    assert data.log_post_inc.map(math.isfinite).all()

    model, _ = run_itt_regression(data)
    coefficient = float(model.params["treated"])
    assert model.cov_type == "cluster"
    assert abs(coefficient - 0.0803) < 0.0001
    lower, upper = model.conf_int().loc["treated"]
    assert lower < coefficient < upper
    print(
        f"{len(data)} of {len(base)} synthetic households retained in "
        f"{data.cluster_id.nunique()} clusters. ITT={coefficient:.4f} log points; "
        f"cluster-robust 95% CI [{lower:.4f}, {upper:.4f}]."
    )


if __name__ == "__main__":
    main()
