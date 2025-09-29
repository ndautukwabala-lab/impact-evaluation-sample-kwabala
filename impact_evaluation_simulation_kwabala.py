#!/usr/bin/env python3
"""
Impact Evaluation Simulation — Research Assistant Sample
Author: Kwabala Ndautu
File: impact_evaluation_simulation_kwabala.py

Purpose
-------
Demonstrate reproducible research code for a cluster-randomized household survey.
See README for details.
"""
from __future__ import annotations
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from pathlib import Path

DEFAULT_SEED = 42

def generate_synthetic_household_data(n_clusters=60, hh_per_cluster=40, seed=DEFAULT_SEED):
    np.random.seed(seed)
    clusters = np.arange(1, n_clusters + 1)
    cluster_treated = pd.Series(np.random.binomial(1, 0.5, size=n_clusters), index=clusters, name="cluster_treated")

    records_base = []
    records_end = []
    enumerators = np.arange(1, 16)
    strata = np.random.choice(['urban', 'periurban', 'rural'], size=n_clusters)
    for c in clusters:
        treated = int(cluster_treated.loc[c])
        stratum = strata[c-1]
        for i in range(hh_per_cluster):
            hh_id = f"C{c:02d}-H{i:03d}"
            age_head = np.random.normal(44, 12)
            female_head = np.random.binomial(1, 0.35)
            hh_size = int(max(1, round(np.random.normal(5, 2))))
            education_years = int(max(0, round(np.random.normal(9, 3))))
            asset_index = float(np.random.normal(0,1))
            base_income = float(np.exp(np.random.normal(7.5, 0.5)))
            if stratum == 'urban':
                base_income *= 1.15
            elif stratum == 'rural':
                base_income *= 0.9
            growth = float(np.random.normal(0.05, 0.08))
            trt_effect = 0.08 if treated else 0.0
            het = 0.004 * (education_years - 9)
            end_income = base_income * (1 + growth + trt_effect + het) * np.exp(np.random.normal(0, 0.05))
            enumerator_id = int(np.random.choice(enumerators))
            records_base.append(dict(
                household_id=hh_id,
                cluster_id=int(c),
                stratum=stratum,
                enumerator_id=enumerator_id,
                age_head=float(age_head),
                female_head=int(female_head),
                hh_size=int(hh_size),
                education_years=int(education_years),
                asset_index=float(asset_index),
                baseline_income=float(base_income),
                interview_date="2024-11-15",
                weight=float(np.random.uniform(0.8, 1.2)),
                treatment_cluster=int(treated)
            ))
            records_end.append(dict(
                household_id=hh_id,
                cluster_id=int(c),
                enumerator_id=enumerator_id,
                post_income=float(end_income),
                interview_date="2025-08-20",
                weight=float(np.random.uniform(0.8, 1.2)),
                treatment_cluster=int(treated)
            ))
    baseline = pd.DataFrame.from_records(records_base)
    endline = pd.DataFrame.from_records(records_end)
    return baseline, endline

def clean_and_engineer(df_base, df_end):
    df = df_base.merge(df_end[['household_id','post_income','interview_date']].rename(columns={'interview_date':'end_interview_date'}),
                       on='household_id', how='inner')
    numeric_cols = ['age_head','hh_size','education_years','asset_index','baseline_income','post_income','weight']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df[(df['age_head'].between(15,100)) & (df['hh_size'].between(1,20))]
    df = df.replace([np.inf,-np.inf], np.nan).dropna(subset=['baseline_income','post_income'])
    df['log_base_inc'] = np.log(df['baseline_income'])
    df['log_post_inc'] = np.log(df['post_income'])
    df['treated'] = df['treatment_cluster'].astype(int)
    df['female_head'] = df['female_head'].astype(int)
    df['stratum'] = df['stratum'].astype('category')
    df['cluster_id'] = df['cluster_id'].astype(int)
    for c in ['age_head','education_years','hh_size','asset_index','log_base_inc']:
        df[f'c_{c}'] = df[c] - df[c].mean()
    return df

def run_itt_regression(df, weight=False):
    formula = "log_post_inc ~ treated + c_log_base_inc + c_hh_size + female_head + c_age_head + c_education_years + c_asset_index + C(stratum)"
    if weight:
        model = smf.wls(formula, data=df, weights=df['weight']).fit(cov_type='cluster', cov_kwds={'groups': df['cluster_id']})
    else:
        model = smf.ols(formula, data=df).fit(cov_type='cluster', cov_kwds={'groups': df['cluster_id']})
    summ = pd.DataFrame({
        'term': model.params.index,
        'estimate': model.params.values,
        'std_error': model.bse.values,
        't_value': model.tvalues.values,
        'p_value': model.pvalues.values
    })
    return model, summ

def plot_outcome_by_treatment(df, outdir):
    means = df.groupby('treated')['log_post_inc'].mean()
    fig, ax = plt.subplots(figsize=(6,4))
    means.plot(kind='bar', ax=ax)
    ax.set_xlabel('Treatment group (0=Control, 1=Treatment)')
    ax.set_ylabel('Mean log(Post Income)')
    ax.set_title('Mean Log Post-Income by Treatment Status')
    outpath = Path(outdir)/'plot_mean_log_post_income_by_treatment.png'
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    return outpath

def main(seed=DEFAULT_SEED, weighted=False, outdir='outputs'):
    np.random.seed(seed)
    outdir_path = Path(outdir)
    outdir_path.mkdir(parents=True, exist_ok=True)
    base, end = generate_synthetic_household_data(seed=seed)
    df = clean_and_engineer(base, end)
    cleaned_path = outdir_path/'cleaned_household_panel.csv'
    df.to_csv(cleaned_path, index=False)
    model, tidy = run_itt_regression(df, weight=weighted)
    reg_txt = outdir_path/'itt_regression_summary.txt'
    with open(reg_txt, 'w', encoding='utf-8') as f:
        f.write(model.summary().as_text())
    tidy_path = outdir_path/'itt_regression_tidy.csv'
    tidy.to_csv(tidy_path, index=False)
    plot_path = plot_outcome_by_treatment(df, outdir_path)
    codebook = {
        'household_id': 'Unique household identifier',
        'cluster_id': 'Randomization unit; cluster-level treatment assignment',
        'treated': '1 if cluster assigned to treatment; 0 otherwise',
        'baseline_income': 'Household income at baseline (synthetic)',
        'post_income': 'Household income at endline (synthetic)',
        'log_base_inc': 'Natural log of baseline income',
        'log_post_inc': 'Natural log of post income',
        'female_head': '1 if female household head; 0 otherwise',
        'hh_size': 'Household size (count)',
        'age_head': 'Age of household head (years)',
        'education_years': 'Years of schooling of head',
        'asset_index': 'Synthetic asset wealth index (std normal)',
        'stratum': 'Sampling stratum (urban/periurban/rural)',
        'weight': 'Sampling weight (synthetic)'
    }
    codebook_path = outdir_path/'codebook.json'
    with open(codebook_path, 'w', encoding='utf-8') as f:
        f.write(json.dumps(codebook, indent=2))
    print('Outputs saved to', outdir_path)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--weighted', action='store_true')
    parser.add_argument('--outdir', type=str, default='outputs')
    args = parser.parse_args()
    main(seed=args.seed, weighted=args.weighted, outdir=args.outdir)
