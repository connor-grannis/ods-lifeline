"""Centralised path resolution — run-scoped artifact layout.

Layout:
    artifacts/runs/<timestamp>_<run_id>/<stage>/
"""
from __future__ import annotations

import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("DATA_ROOT", "./data"))
ARTIFACT_ROOT = Path(os.environ.get("ARTIFACT_ROOT", "./data/artifacts"))
EXTERNAL = DATA_ROOT / "external"
INTERIM = DATA_ROOT / "interim"
PROCESSED = DATA_ROOT / "processed"


def run_root(run_id: str) -> Path:
    p = ARTIFACT_ROOT / "runs" / run_id
    p.mkdir(parents=True, exist_ok=True)
    return p


def stage_path(run_id: str, stage: str) -> Path:
    p = run_root(run_id) / stage
    p.mkdir(parents=True, exist_ok=True)
    return p
