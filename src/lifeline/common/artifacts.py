"""Artifact store: run-scoped writes with provenance sidecar.

Each artifact gets a .meta.json sidecar containing:
  - content_hash, input_hashes, git_sha, config_snapshot, written_at, stage, run_id
"""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from lifeline.common.hashing import fingerprint_file


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def write_artifact(
    path: Path,
    *,
    stage: str,
    run_id: str,
    input_hashes: dict[str, str] | None = None,
    config_snapshot: dict | None = None,
) -> dict:
    meta = {
        "run_id": run_id,
        "stage": stage,
        "content_hash": fingerprint_file(str(path)),
        "input_hashes": input_hashes or {},
        "git_sha": _git_sha(),
        "config_snapshot": config_snapshot or {},
        "written_at": datetime.now(timezone.utc).isoformat(),
    }
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def read_meta(path: Path) -> dict:
    return json.loads(path.with_suffix(".meta.json").read_text())


def write_manifest(run_id: str, run_root: Path, entries: dict[str, dict]) -> Path:
    manifest = {
        "run_id": run_id,
        "git_sha": _git_sha(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "artifacts": entries,
    }
    p = run_root / "manifest.json"
    p.write_text(json.dumps(manifest, indent=2))
    return p
