"""Vocal separation using Demucs."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def separate_vocals(
    audio_path: Path,
    output_dir: Path,
    config: dict[str, Any] | None = None,
) -> Path:
    """Separate vocals from audio using Demucs htdemucs model.

    Returns path to vocals.wav.
    """
    config = config or {}
    demucs_cfg = config.get("demucs", {})
    model = demucs_cfg.get("model", "htdemucs")
    device = demucs_cfg.get("device", "cuda")

    output_dir.mkdir(parents=True, exist_ok=True)
    vocals_out = output_dir / "vocals.wav"

    if vocals_out.exists():
        return vocals_out

    cmd = [
        sys.executable, "-m", "demucs",
        "--two-stems", "vocals",
        "-n", model,
        "-d", device,
        "-o", str(output_dir / "_demucs_raw"),
        str(audio_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(
            f"Demucs failed (is torch/demucs installed?):\n{result.stderr}"
        )

    # Demucs output: {out}/{model}/{track_name}/vocals.wav
    raw_dir = output_dir / "_demucs_raw" / model
    candidates = list(raw_dir.rglob("vocals.wav"))
    if not candidates:
        raise RuntimeError(f"Demucs output not found under {raw_dir}")

    shutil.copy2(candidates[0], vocals_out)
    return vocals_out
