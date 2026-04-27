"""CRISP-DM pipeline CLI — sequential stage runner.

Usage:
    lifeline run --stage all
    lifeline run --stage data_understanding
    lifeline run --run-id <existing_id> --stage evaluation
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Annotated

import typer
from loguru import logger

from lifeline.common.logging import configure_logging
from lifeline.common.paths import run_root, stage_path

app = typer.Typer(help="lifeline pipeline CLI")

STAGE_ORDER = [
    "cohort_label",
    "eda_temporal",
    "cleaning",
    "timeseries_builder",
    "modeling_strategy",
    "training",
    "evaluation",
    "interpretability",
    "monitoring",
]

STAGE_GROUPS: dict[str, list[str]] = {
    "data_understanding": ["cohort_label", "eda_temporal"],
    "data_prep": ["cleaning", "timeseries_builder"],
    "modeling": ["modeling_strategy", "training"],
    "evaluation": ["evaluation", "interpretability"],
    "monitoring": ["monitoring"],
    "all": STAGE_ORDER,
}


def _make_run_id() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    short = str(uuid.uuid4())[:6]
    return f"{ts}_{short}"


def _run_stages(stages: list[str], run_id: str) -> dict:
    """Execute pipeline stages sequentially, passing state between them."""
    state: dict = {
        "run_id": run_id,
        "artifacts": {},
        "context": {},
        "config": {},
        "summary": {},
        "errors": [],
    }

    for stage_name in stages:
        logger.info(f"[{run_id}] Running stage: {stage_name}")
        # Stages are stubs — each will be implemented as a plain function
        # that reads from state["context"] and writes back to it.
        state["summary"][stage_name] = {"status": "stub"}
        logger.info(f"[{run_id}] Stage {stage_name}: stub (not yet implemented)")

    return state


@app.command()
def run(
    stage: Annotated[str, typer.Option(help=f"One of: {', '.join(STAGE_GROUPS)}")] = "all",
    run_id: Annotated[str | None, typer.Option(help="Resume an existing run")] = None,
) -> None:
    if stage not in STAGE_GROUPS:
        typer.echo(f"Unknown stage '{stage}'. Choose from: {', '.join(STAGE_GROUPS)}", err=True)
        raise typer.Exit(1)

    run_id = run_id or _make_run_id()
    configure_logging(run_id=run_id)

    nodes = STAGE_GROUPS[stage]
    final = _run_stages(nodes, run_id)

    rroot = run_root(run_id)
    manifest = {
        "run_id": run_id,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "summary": final["summary"],
    }
    (rroot / "manifest.json").write_text(json.dumps(manifest, indent=2))

    if final["errors"]:
        typer.echo(f"[FAILED] {final['errors']}", err=True)
        raise typer.Exit(1)

    typer.echo(f"[OK] run_id={run_id}  artifacts={list(final['artifacts'].keys())}")


if __name__ == "__main__":
    app()
