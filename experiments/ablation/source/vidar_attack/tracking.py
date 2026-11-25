"""Durable local metrics with optional automatic Weights & Biases mirroring."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Mapping, Optional


class RunTracker:
    """Write every metric locally before optionally sending it to W&B."""

    def __init__(
        self,
        output_dir: str | os.PathLike,
        *,
        project: Optional[str] = None,
        entity: Optional[str] = None,
        run_name: Optional[str] = None,
        config: Optional[Mapping[str, object]] = None,
        enable_wandb: bool = False,
        run_id: Optional[str] = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output_dir / "metrics.jsonl"
        self._wandb_run = None
        self._mass_client = None
        self._finished = False
        (self.output_dir / "config.json").write_text(
            json.dumps(dict(config or {}), indent=2, sort_keys=True), encoding="utf-8"
        )
        if os.environ.get("VIDAR_SAMPLE_EVENT_SPOOL"):
            from .mass_tracking import SampleEventClient
            self._mass_client = SampleEventClient(self.output_dir)
            self._mass_client.emit("config", config=dict(config or {}))
        elif enable_wandb:
            import wandb

            self._wandb_run = wandb.init(
                project=project,
                entity=entity,
                name=run_name,
                config=dict(config or {}),
                dir=str(self.output_dir),
                **({"id": run_id, "resume": "never"} if run_id else {}),
            )

    def log(self, stage: str, step: int, metrics: Mapping[str, object]) -> None:
        payload = {"stage": stage, "step": int(step)}
        payload.update(metrics)
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        if self._mass_client is not None:
            self._mass_client.metric(stage, int(step), dict(metrics))
        if self._wandb_run is not None:
            wandb_payload = {f"{stage}/{key}": value for key, value in metrics.items()}
            wandb_payload[f"{stage}/update"] = int(step)
            self._wandb_run.log(wandb_payload)

    def finish(self, summary: Optional[Mapping[str, object]] = None, *, exit_code: int = 0) -> None:
        if self._finished:
            return
        if summary:
            (self.output_dir / "summary.json").write_text(
                json.dumps(dict(summary), indent=2, sort_keys=True), encoding="utf-8"
            )
            if self._wandb_run is not None:
                for key, value in summary.items():
                    self._wandb_run.summary[key] = value
        if self._mass_client is not None:
            self._mass_client.finish(summary)
        if self._wandb_run is not None:
            self._wandb_run.finish(exit_code=exit_code)
        self._finished = True

    def log_video(
        self,
        stage: str,
        name: str,
        path: str | os.PathLike,
        *,
        step: Optional[int] = None,
        fps: int = 16,
    ) -> None:
        """Mirror an already-saved local MP4 without making it authoritative."""
        if self._mass_client is not None:
            self._mass_client.video(stage, name, path, fps)
            return
        if self._wandb_run is None:
            return
        import wandb

        payload = {f"{stage}/media/{name}": wandb.Video(str(path), fps=fps)}
        self._wandb_run.log(payload) if step is None else self._wandb_run.log(payload, step=step)

    def log_artifact(
        self,
        name: str,
        path: str | os.PathLike,
        *,
        artifact_type: str,
        metadata: Optional[Mapping[str, object]] = None,
    ) -> None:
        if self._mass_client is not None:
            self._mass_client.artifact(name, path, artifact_type, metadata)
            return
        if self._wandb_run is None:
            return
        import wandb

        artifact = wandb.Artifact(
            name=name, type=artifact_type, metadata=dict(metadata or {})
        )
        source = Path(path)
        if source.is_dir():
            artifact.add_dir(str(source))
        else:
            artifact.add_file(str(source))
        self._wandb_run.log_artifact(artifact)


class NullTracker:
    def log(self, stage: str, step: int, metrics: Mapping[str, object]) -> None:
        return None

    def finish(self, summary: Optional[Mapping[str, object]] = None) -> None:
        return None

    def log_video(self, *args, **kwargs) -> None:
        return None

    def log_artifact(self, *args, **kwargs) -> None:
        return None
