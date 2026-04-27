"""Living data dictionary: captures column stats on raw data, merges external
definitions, and tracks every ETL transformation applied to the dataset.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd


def _normalize(s: str) -> str:
    """Strip case, spaces, and punctuation for fuzzy field-name matching."""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _col_stats(series: pd.Series) -> dict[str, Any]:
    n = len(series)
    n_miss = int(series.isna().sum())
    return {
        "dtype": str(series.dtype),
        "n_obs": n,
        "n_valid": n - n_miss,
        "n_missing": n_miss,
        "missing_pct": round(100 * n_miss / n, 2) if n > 0 else 0.0,
    }


_EXCEL_COL_MAP = {
    "Business Meaning / Description": "business_meaning",
    "Data Type & Format": "data_type_format",
    "Allowed Values / Range": "allowed_values",
    "Source System": "source_system",
    "Completeness": "completeness_rating",
    "Role in Modeling": "role_in_modeling",
    "Data Quality / Transformation Notes": "quality_notes",
    "Update Frequency / Refresh Rate": "update_frequency",
    "Privacy /Sensitivity": "privacy",
    "Privacy /Sensitivity Detail": "privacy_detail",
}

_META_DEFAULTS: dict[str, Any] = {
    "stage_introduced": "",
    "stage_last_modified": "",
    "dropped": False,
    "derived_from": [],
    "transformations_applied": [],
    "business_meaning": "",
    "data_type_format": "",
    "allowed_values": "",
    "source_system": "",
    "completeness_rating": "",
    "role_in_modeling": "",
    "quality_notes": "",
    "update_frequency": "",
    "privacy": "",
    "privacy_detail": "",
}

_TO_DF_COL_ORDER = [
    "stage_introduced", "stage_last_modified", "dropped",
    "dtype", "n_obs", "n_valid", "n_missing", "missing_pct", "size_bytes",
    "business_meaning", "data_type_format", "allowed_values",
    "source_system", "completeness_rating", "role_in_modeling",
    "quality_notes", "update_frequency", "privacy", "privacy_detail",
    "derived_from", "transformations_applied",
]


class DataDictionary:
    """Column-level metadata store with ETL transformation tracking.

    Typical usage::

        dd = DataDictionary.from_dataframe(df_raw, stage="raw")
        dd.merge_definitions(pd.read_excel("data_dictionary.xlsx"))
        # ... apply a transform ...
        dd.record_transform("type_correction", "Parsed date strings", df_after=df)
        dd.save("data/processed/data_dictionary_etl.xlsx")
    """

    def __init__(self) -> None:
        self._meta: dict[str, dict[str, Any]] = {}
        self._log: list[dict[str, Any]] = []
        # per-column stats at the most recently recorded stage
        self._current: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, stage: str = "raw") -> "DataDictionary":
        """Snapshot all columns in *df* and mark this as the origin stage."""
        dd = cls()
        mem = df.memory_usage(deep=False)
        for col in df.columns:
            stats = _col_stats(df[col])
            size = int(mem.get(col, 0))
            dd._meta[col] = {
                **stats,
                "size_bytes": size,
                **{k: (list(v) if isinstance(v, list) else v) for k, v in _META_DEFAULTS.items()},
                "stage_introduced": stage,
                "stage_last_modified": stage,
            }
            dd._current[col] = {**stats, "size_bytes": size}
        return dd

    # ------------------------------------------------------------------
    # Definition merging
    # ------------------------------------------------------------------

    def merge_definitions(
        self,
        dd_df: pd.DataFrame,
        name_col: str = "Field Name",
    ) -> "DataDictionary":
        """Merge business definitions from an external data dictionary DataFrame.

        Matches rows to columns by normalizing both the ``name_col`` values and
        the existing column names (removes case, spaces, punctuation), so for
        example ``"Organ Outcome"`` matches the column ``organ_outcome``.

        Args:
            dd_df: DataFrame from the external data dictionary (e.g. the Excel
                   file loaded with ``pd.read_excel``).
            name_col: Column in *dd_df* that holds the field name.
        """
        norm_map: dict[str, str] = {_normalize(c): c for c in self._meta}
        matched, unmatched = 0, 0
        for _, row in dd_df.iterrows():
            key = _normalize(str(row.get(name_col, "")))
            col = norm_map.get(key)
            if col is None:
                unmatched += 1
                continue
            for src, dest in _EXCEL_COL_MAP.items():
                val = row.get(src, "")
                self._meta[col][dest] = "" if pd.isna(val) else str(val)
            matched += 1
        print(
            f"merge_definitions: {matched} matched, {unmatched} unmatched "
            f"(of {len(dd_df)} rows in external dictionary)"
        )
        return self

    # ------------------------------------------------------------------
    # Transform tracking
    # ------------------------------------------------------------------

    def record_transform(
        self,
        stage: str,
        description: str,
        df_after: pd.DataFrame,
        columns_added: list[str] | None = None,
        columns_dropped: list[str] | None = None,
        columns_modified: list[str] | None = None,
        derived_from: dict[str, list[str]] | None = None,
        metadata: dict[str, dict[str, Any]] | None = None,
    ) -> "DataDictionary":
        """Record an ETL step and update column stats from *df_after*.

        ``metadata`` is an optional dict of ``{column: {field: value}}`` pairs
        that sets or overwrites any metadata fields (e.g. ``business_meaning``,
        ``quality_notes``, ``allowed_values``) for the named columns.  Useful
        for documenting derived columns that have no entry in the external
        data dictionary::

            dd.record_transform(
                stage="age_parsing",
                description="Parsed age_value into years.",
                df_after=df,
                columns_added=["age_at_listing"],
                derived_from={"age_at_listing": ["age_value"]},
                metadata={
                    "age_at_listing": {
                        "business_meaning": "Donor age in years at time of listing.",
                        "data_type_format": "Float",
                        "allowed_values": "0–120",
                    }
                },
            )

        Added, dropped, and modified columns are auto-detected from the diff
        between the previous snapshot and *df_after*, but can be overridden
        with the explicit keyword arguments.

        Args:
            stage: Short identifier for this step (used as a key in the log).
            description: Human-readable description of the transformation.
            df_after: The DataFrame *after* applying the transformation.
            columns_added: Override auto-detected new columns.
            columns_dropped: Override auto-detected removed columns.
            columns_modified: Override auto-detected changed columns.
            derived_from: Maps new column name → list of source column names
                          (e.g. ``{"event_time": ["death_date_ehr", "listing_date"]}``).
        """
        mem = df_after.memory_usage(deep=False)
        new_stats: dict[str, dict] = {
            col: {**_col_stats(df_after[col]), "size_bytes": int(mem.get(col, 0))}
            for col in df_after.columns
        }

        old_cols = set(self._current)
        new_cols = set(new_stats)

        eff_added = set(columns_added) if columns_added is not None else (new_cols - old_cols)
        eff_dropped = set(columns_dropped) if columns_dropped is not None else (old_cols - new_cols)
        eff_modified = (
            set(columns_modified) if columns_modified is not None
            else {
                col for col in old_cols & new_cols
                if (
                    new_stats[col]["dtype"] != self._current[col]["dtype"]
                    or new_stats[col]["n_missing"] != self._current[col]["n_missing"]
                )
            }
        )

        derived_from = derived_from or {}

        for col in eff_added:
            s = new_stats[col]
            self._meta[col] = {
                **s,
                **{k: (list(v) if isinstance(v, list) else v) for k, v in _META_DEFAULTS.items()},
                "stage_introduced": stage,
                "stage_last_modified": stage,
                "derived_from": list(derived_from.get(col, [])),
                "transformations_applied": [stage],
            }

        for col in eff_dropped:
            if col in self._meta:
                self._meta[col]["dropped"] = True
                self._meta[col]["stage_last_modified"] = stage
                self._meta[col]["transformations_applied"].append(stage)

        for col in eff_modified:
            if col in self._meta:
                s = new_stats[col]
                self._meta[col].update({k: s[k] for k in ("dtype", "n_obs", "n_valid", "n_missing", "missing_pct", "size_bytes")})
                self._meta[col]["stage_last_modified"] = stage
                if stage not in self._meta[col]["transformations_applied"]:
                    self._meta[col]["transformations_applied"].append(stage)

        rows_before = next(iter(self._current.values()), {}).get("n_obs", 0)
        rows_after = next(iter(new_stats.values()), {}).get("n_obs", 0)

        self._log.append({
            "stage": stage,
            "description": description,
            "rows_before": rows_before,
            "rows_after": rows_after,
            "rows_delta": rows_after - rows_before,
            "columns_added": sorted(eff_added),
            "columns_dropped": sorted(eff_dropped),
            "columns_modified": sorted(eff_modified),
        })

        if metadata:
            for col, fields in metadata.items():
                if col in self._meta:
                    self._meta[col].update(fields)

        self._current = new_stats
        return self

    def update_metadata(self, column: str, **fields: Any) -> "DataDictionary":
        """Update metadata fields for a single column without recording a transform."""
        if column not in self._meta:
            raise KeyError(f"Column {column!r} not in dictionary.")
        self._meta[column].update(fields)
        return self

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------

    def to_dataframe(self, include_dropped: bool = False) -> pd.DataFrame:
        """Return column metadata as a tidy DataFrame (one row per column)."""
        rows = [
            {"column": col, **meta}
            for col, meta in self._meta.items()
            if include_dropped or not meta.get("dropped")
        ]
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows).set_index("column")
        ordered = [c for c in _TO_DF_COL_ORDER if c in df.columns] + [
            c for c in df.columns if c not in _TO_DF_COL_ORDER
        ]
        return df[ordered]

    def get_transform_log(self) -> pd.DataFrame:
        """Return the ordered ETL log as a DataFrame."""
        return pd.DataFrame(self._log)

    def save(self, path: str | Path) -> None:
        """Save column metadata and transform log to an Excel workbook.

        Sheet ``columns`` contains full per-column metadata (including dropped
        columns).  Sheet ``transform_log`` contains the ordered ETL log.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            self.to_dataframe(include_dropped=True).to_excel(writer, sheet_name="columns")
            self.get_transform_log().to_excel(writer, sheet_name="transform_log", index=False)
        print(f"Saved → {path}")

    def __len__(self) -> int:
        return len(self._meta)

    def __repr__(self) -> str:
        active = sum(1 for m in self._meta.values() if not m.get("dropped"))
        return f"DataDictionary({active} active columns, {len(self._log)} transforms recorded)"
