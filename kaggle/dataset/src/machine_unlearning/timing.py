"""Wall-clock timing helpers for the Section 8.1 contract."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def human_duration(seconds: float) -> str:
    minutes, secs = divmod(seconds, 60)
    hours, minutes = divmod(int(minutes), 60)
    if hours:
        return f"{hours}h {minutes}m {secs:.2f}s"
    if minutes:
        return f"{int(minutes)}m {secs:.2f}s"
    return f"{secs:.2f}s"


def make_timing_record(
    *,
    job_name: str,
    device: str,
    hardware_name: str,
    start_timestamp: str,
    end_timestamp: str,
    total_seconds: float,
    number_of_epochs: int,
    number_of_training_samples: int,
    per_epoch_seconds: list[float] | None = None,
    notes: str = "",
) -> dict:
    per_epoch_seconds = per_epoch_seconds or []
    average = (
        float(sum(per_epoch_seconds) / len(per_epoch_seconds))
        if per_epoch_seconds
        else None
    )
    return {
        "job_name": job_name,
        "device": device,
        "hardware_name": hardware_name,
        "start_timestamp": start_timestamp,
        "end_timestamp": end_timestamp,
        "total_seconds": float(total_seconds),
        "human_readable_duration": human_duration(total_seconds),
        "number_of_epochs": int(number_of_epochs),
        "number_of_training_samples": int(number_of_training_samples),
        "average_seconds_per_epoch": average,
        "per_epoch_seconds": [float(x) for x in per_epoch_seconds],
        "notes": notes,
    }


def upsert_timing_log(path: str | Path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        payload = json.loads(path.read_text())
    else:
        payload = {"jobs": []}
    jobs = [job for job in payload.get("jobs", []) if job.get("job_name") != record["job_name"]]
    jobs.append(record)
    payload["jobs"] = jobs
    path.write_text(json.dumps(payload, indent=2) + "\n")
