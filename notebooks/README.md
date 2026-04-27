# Notebooks

Notebooks are **exploratory only** — they are not the source of truth.

## Rules

1. Notebooks must not be imported by `src/` code
2. Finalized logic must be moved to `src/lifeline/` before merging
3. Clear all outputs before committing (`jupyter nbconvert --clear-output`)
4. Number notebooks by CRISP-DM phase

## Notebooks

| Notebook | Phase | Purpose |
|----------|-------|---------|
| `01_data_inventory.ipynb` | Data Understanding | What tables/columns exist |
| `02_eda_temporal.ipynb` | Data Understanding | Time distributions, censoring patterns |
| `03_eda_clinical.ipynb` | Data Understanding | Lab/vital distributions by outcome |
| `04_feature_prototyping.ipynb` | Data Preparation | Feature engineering experiments |
| `05_model_sandbox.ipynb` | Modeling | Quick model comparisons |
