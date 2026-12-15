"""End-to-end pipeline orchestrator."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

from cb_bili_agent.modules.download import download_video
from cb_bili_agent.modules.metadata import generate_metadata
from cb_bili_agent.modules.render import render_video
from cb_bili_agent.modules.transcribe import transcribe_audio
from cb_bili_agent.modules.translate import translate_subtitles
from cb_bili_agent.utils.srt import read_srt

console = Console()


def _safe_dirname(title: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]', "_", title)
    return cleaned[:80].strip() or "video"


@dataclass
class PipelineResult:
    work_dir: Path
    video_path: Path
    english_srt: Path
    bilingual_srt: Path
    output_video: Path
    metadata_txt: Path
    metadata: dict[str, Any] = field(default_factory=dict)
    elapsed_seconds: float = 0.0


def run_pipeline(
    url: str,
    config: dict[str, Any],
    *,
    skip_download: bool = False,
    local_video: Path | None = None,
    skip_render: bool = False,
    skip_metadata: bool = False,
) -> PipelineResult:
    """Run the full V1.0 pipeline: download -> transcribe -> translate -> render -> metadata."""
    start = time.time()
    base_output = Path(config.get("output", {}).get("base_dir", "./output"))

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:

        # Step 1: Download
        if skip_download and local_video:
            task = progress.add_task("Using local video...", total=None)
            video_path = local_video
            work_dir = base_output / _safe_dirname(video_path.stem)
            work_dir.mkdir(parents=True, exist_ok=True)
            title = video_path.stem
            progress.update(task, description="[green]Local video loaded")
        else:
            task = progress.add_task("Downloading video (yt-dlp)...", total=None)
            temp_dir = base_output / "_download"
            dl_result = download_video(url, temp_dir, config)
            title = dl_result.title
            work_dir = base_output / _safe_dirname(title)
            work_dir.mkdir(parents=True, exist_ok=True)

            video_path = work_dir / dl_result.video_path.name
            if dl_result.video_path != video_path:
                dl_result.video_path.rename(video_path)

            if dl_result.audio_path and dl_result.audio_path.exists():
                audio_path = work_dir / dl_result.audio_path.name
                if dl_result.audio_path != audio_path:
                    dl_result.audio_path.rename(audio_path)
            else:
                audio_path = work_dir / f"{video_path.stem}.wav"
            progress.update(task, description=f"[green]Downloaded: {title}")

        audio_path = work_dir / f"{video_path.stem}.wav"
        if not audio_path.exists():
            # Use video file directly if no separate audio
            audio_path = video_path

        # Step 2: Transcribe
        task = progress.add_task("Transcribing (faster-whisper)...", total=None)
        english_srt = work_dir / "subtitles_en.srt"
        if not english_srt.exists():
            entries = transcribe_audio(audio_path, english_srt, config)
        else:
            entries = read_srt(english_srt)
        progress.update(task, description=f"[green]Transcribed {len(entries)} segments")

        # Step 3: Translate
        task = progress.add_task("Translating (LLM bilingual)...", total=None)
        bilingual_srt = work_dir / "subtitles_bilingual.srt"
        if not bilingual_srt.exists():
            bilingual_entries = translate_subtitles(entries, bilingual_srt, config)
        else:
            bilingual_entries = read_srt(bilingual_srt)
        progress.update(task, description="[green]Bilingual subtitles ready")

        # Step 4: Render
        output_video = work_dir / f"{video_path.stem}_bilingual.mp4"
        if skip_render:
            progress.add_task("[yellow]Render skipped", total=None)
        elif not output_video.exists():
            task = progress.add_task("Rendering (FFmpeg)...", total=None)
            render_video(video_path, bilingual_srt, output_video, config)
            progress.update(task, description=f"[green]Rendered: {output_video.name}")
        else:
            progress.add_task("[green]Using existing rendered video", total=None)

        # Step 5: Metadata
        metadata_txt = work_dir / "bilibili_metadata.txt"
        metadata: dict[str, Any] = {}
        if skip_metadata:
            progress.add_task("[yellow]Metadata generation skipped", total=None)
        else:
            task = progress.add_task("Generating Bilibili metadata...", total=None)
            metadata = generate_metadata(title, bilingual_entries, metadata_txt, config)
            progress.update(task, description="[green]Metadata saved")

    elapsed = time.time() - start
    result = PipelineResult(
        work_dir=work_dir,
        video_path=video_path,
        english_srt=english_srt,
        bilingual_srt=bilingual_srt,
        output_video=output_video,
        metadata_txt=metadata_txt,
        metadata=metadata,
        elapsed_seconds=elapsed,
    )

    console.print(
        Panel(
            f"[bold green]Pipeline complete![/bold green]\n\n"
            f"Work dir: {work_dir}\n"
            f"Output video: {output_video}\n"
            f"Bilingual SRT: {bilingual_srt}\n"
            f"Metadata: {metadata_txt}\n"
            f"Elapsed: {elapsed / 60:.1f} min",
            title="CB-BiliAgent V1.0",
        )
    )
    return result
