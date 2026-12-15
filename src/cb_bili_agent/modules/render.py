"""FFmpeg video rendering with hard-coded subtitles."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from cb_bili_agent.utils.cancel import PipelineCancelled


def _escape_ffmpeg_path(path: Path) -> str:
    """Escape path for FFmpeg subtitles filter on Windows."""
    resolved = str(path.resolve())
    # FFmpeg filter requires forward slashes and escaped colons on Windows
    return resolved.replace("\\", "/").replace(":", "\\:")


def _safe_subtitle_copy(subtitle_path: Path) -> tuple[Path, Path]:
    """把字幕复制到无特殊字符的临时路径，返回 (安全副本, 临时目录)。

    ffmpeg 的 ass/subtitles 滤镜参数里，路径含**单引号**或**逗号**会把滤镜表达式
    截断：如视频标题 "…Fallin', Heat" 会让 `ass='…Fallin', Heat/xxx.ass'` 里的
    后半截被当成滤镜名 → 报 `No such filter: 'Heat/xxx.ass'`。
    逐字符转义 ffmpeg 滤镜语法很容易漏（' , [ ] ; = 都是敏感字符），
    复制到系统临时目录更可靠。
    """
    tmpdir = Path(tempfile.mkdtemp(prefix="cb_subs_"))
    safe = tmpdir / f"subs{subtitle_path.suffix or '.ass'}"
    shutil.copy2(subtitle_path, safe)
    return safe, tmpdir


def render_video(
    video_path: Path,
    subtitle_path: Path,
    output_path: Path,
    config: dict[str, Any],
    *,
    ass_template: str | None = None,
    cancel_event=None,
) -> Path:
    """Burn subtitles into video using FFmpeg."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError(
            "FFmpeg not found in PATH. Install FFmpeg and add it to PATH."
        )

    render_cfg = config.get("render", {})
    codec = render_cfg.get("video_codec", "libx264")
    crf = render_cfg.get("crf", 23)
    preset = render_cfg.get("preset", "medium")
    font = render_cfg.get("subtitle_font", "Arial")
    fontsize = render_cfg.get("subtitle_fontsize", 18)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # 字幕先复制到安全路径（不带 ' , [ ] 等滤镜敏感字符），再交给 ffmpeg
    safe_sub, tmpdir = _safe_subtitle_copy(subtitle_path)
    try:
        sub_escaped = _escape_ffmpeg_path(safe_sub)

        if subtitle_path.suffix.lower() == ".ass":
            vf = f"ass='{sub_escaped}'"
        else:
            force_style = (
                f"FontName={font},FontSize={fontsize},"
                "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,"
                "Outline=2,Shadow=1,MarginV=30"
            )
            vf = f"subtitles='{sub_escaped}':force_style='{force_style}'"

        cmd = [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-vf", vf,
            "-c:v", codec,
            "-crf", str(crf),
            "-preset", preset,
            "-c:a", "copy",
            str(output_path),
        ]

        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8"
        )
        out, err = "", ""
        while True:
            if cancel_event is not None and cancel_event.is_set():
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
                raise PipelineCancelled()
            try:
                out, err = proc.communicate(timeout=0.5)
                break
            except subprocess.TimeoutExpired:
                continue
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg failed:\n{err}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    return output_path
