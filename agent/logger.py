import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict


@dataclass
class RunPaths:
    run_id: str
    run_dir: Path
    log_path: Path
    summary_path: Path
    screenshots_dir: Path


class RunLogger:
    def __init__(self, base_dir: str = "runs") -> None:
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        run_id = f"run_{timestamp}"
        run_dir = Path(base_dir) / run_id
        screenshots_dir = run_dir / "screenshots"
        run_dir.mkdir(parents=True, exist_ok=True)
        screenshots_dir.mkdir(parents=True, exist_ok=True)
        self.paths = RunPaths(
            run_id=run_id,
            run_dir=run_dir,
            log_path=run_dir / "log.jsonl",
            summary_path=run_dir / "summary.json",
            screenshots_dir=screenshots_dir,
        )

    def log_step(self, record: Dict[str, Any]) -> None:
        with self.paths.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=True) + "\n")

    def save_summary(self, summary: Dict[str, Any]) -> None:
        with self.paths.summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=True, indent=2)

    def screenshot_path(self, step_index: int, label: str) -> str:
        safe_label = "".join(c for c in label if c.isalnum() or c in ("-", "_"))
        filename = f"{step_index:03d}_{safe_label or 'step'}.png"
        return str(self.paths.screenshots_dir / filename)
