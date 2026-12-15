"""CLI entry point for CB-BiliAgent V1.0."""

from __future__ import annotations

import sys
from pathlib import Path

import click
from rich.console import Console

from cb_bili_agent import __version__
from cb_bili_agent.pipeline import run_pipeline
from cb_bili_agent.utils.config import load_config

console = Console()


@click.group()
@click.version_option(__version__, prog_name="cb-bili-agent")
def cli():
    """CB-BiliAgent: Chris Brown B站二创 AI Agent CLI."""
    pass


@cli.command("run")
@click.argument("url")
@click.option("--config", "-c", default=None, help="Path to config.yaml")
@click.option("--skip-render", is_flag=True, help="Skip FFmpeg rendering step")
@click.option("--skip-metadata", is_flag=True, help="Skip metadata generation")
def run_cmd(url: str, config: str | None, skip_render: bool, skip_metadata: bool):
    """Run full pipeline from YouTube/IG URL.

    Example:
        cb-bili-agent run "https://www.youtube.com/watch?v=xxxxx"
    """
    cfg = load_config(config)
    try:
        run_pipeline(
            url,
            cfg,
            skip_render=skip_render,
            skip_metadata=skip_metadata,
        )
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)


@cli.command("transcribe")
@click.argument("audio", type=click.Path(exists=True, path_type=Path))
@click.option("--config", "-c", default=None)
@click.option("--output", "-o", default=None, type=click.Path(path_type=Path))
def transcribe_cmd(audio: Path, config: str | None, output: Path | None):
    """Transcribe local audio/video file to English SRT."""
    from cb_bili_agent.modules.transcribe import transcribe_audio

    cfg = load_config(config)
    out = output or audio.with_suffix(".srt")
    entries = transcribe_audio(audio, out, cfg)
    console.print(f"[green]Done:[/green] {len(entries)} segments -> {out}")


@cli.command("translate")
@click.argument("srt", type=click.Path(exists=True, path_type=Path))
@click.option("--config", "-c", default=None)
@click.option("--output", "-o", default=None, type=click.Path(path_type=Path))
def translate_cmd(srt: Path, config: str | None, output: Path | None):
    """Translate English SRT to bilingual Chinese/English SRT."""
    from cb_bili_agent.modules.translate import translate_subtitles
    from cb_bili_agent.utils.srt import read_srt

    cfg = load_config(config)
    out = output or srt.with_name(srt.stem + "_bilingual.srt")
    entries = read_srt(srt)
    translate_subtitles(entries, out, cfg)
    console.print(f"[green]Done:[/green] {out}")


@cli.command("render")
@click.argument("video", type=click.Path(exists=True, path_type=Path))
@click.argument("subtitle", type=click.Path(exists=True, path_type=Path))
@click.option("--config", "-c", default=None)
@click.option("--output", "-o", default=None, type=click.Path(path_type=Path))
def render_cmd(
    video: Path, subtitle: Path, config: str | None, output: Path | None
):
    """Burn subtitles into video with FFmpeg."""
    from cb_bili_agent.modules.render import render_video

    cfg = load_config(config)
    out = output or video.with_name(video.stem + "_bilingual.mp4")
    render_video(video, subtitle, out, cfg)
    console.print(f"[green]Done:[/green] {out}")


@cli.command("local")
@click.argument("video", type=click.Path(exists=True, path_type=Path))
@click.option("--config", "-c", default=None)
@click.option("--skip-render", is_flag=True)
@click.option("--skip-metadata", is_flag=True)
def local_cmd(
    video: Path, config: str | None, skip_render: bool, skip_metadata: bool
):
    """Run pipeline on a local video file (skip download)."""
    cfg = load_config(config)
    try:
        run_pipeline(
            url="",
            config=cfg,
            skip_download=True,
            local_video=video,
            skip_render=skip_render,
            skip_metadata=skip_metadata,
        )
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)


@cli.command("webui")
@click.option("--host", default="127.0.0.1", help="WebUI host")
@click.option("--port", default=7860, type=int, help="WebUI port")
@click.option("--share", is_flag=True, help="Create public Gradio link")
def webui_cmd(host: str, port: int, share: bool):
    """Launch Gradio WebUI (V2.0 visual workbench)."""
    from cb_bili_agent.webui.app import launch

    console.print(f"[green]Starting WebUI at http://{host}:{port}[/green]")
    launch(host=host, port=port, share=share)


def main():
    cli()


if __name__ == "__main__":
    main()
