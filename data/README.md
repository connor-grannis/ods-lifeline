# Data Directory

**Never commit raw PHI or identified patient data.**

## Layout

| Dir | Contents | Tracked by |
|-----|----------|------------|
| `external/` | External reference data (non-PHI) | git |
| `interim/` | Cached de-identified extracts | DVC / .gitignore |
| `processed/` | Feature tables | DVC / .gitignore |
| `artifacts/` | Versioned pipeline outputs | DVC / .gitignore |

## Adding Data

1. Place de-identified extracts in `interim/`
2. Run `make build-dataset` to produce `processed/` and `artifacts/`
3. Track large files with DVC: `dvc add data/processed/feature_matrix.parquet`

## Artifact Naming Convention

```
{name}_{fingerprint}_v{version}.{ext}
```

Every artifact has a `.meta.json` sidecar with fingerprint, row count, stage, and timestamp.
