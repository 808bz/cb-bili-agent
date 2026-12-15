"""V2 pipeline with Demucs, ASS templates, and HITL review pause."""

from __future__ import annotations

import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from cb_bili_agent.modules.ass import write_ass
from cb_bili_agent.modules.demucs import separate_vocals
from cb_bili_agent.modules.download import download_video
from cb_bili_agent.modules.lyrics import (
    align_lyrics_to_srt,
    build_initial_prompt,
    fetch_lyrics,
    identify_song,
)
from cb_bili_agent.modules.metadata import generate_metadata
from cb_bili_agent.modules.render import render_video
from cb_bili_agent.modules.transcribe import transcribe_audio
from cb_bili_agent.modules.translate import translate_subtitles
from cb_bili_agent.utils.cancel import PipelineCancelled
from cb_bili_agent.utils.srt import read_srt, write_srt
from cb_bili_agent.utils.task_state import TaskState, list_tasks


def _safe_dirname(title: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]', "_", title)
    return cleaned[:80].strip() or "video"


def _find_task_by_video(base_dir: Path, video_filename: str) -> TaskState | None:
    """按视频文件名匹配已有任务。

    用于本地视频重跑场景：用户把已下载的 mp4 重新放进新建任务时，
    若文件名与某任务的 video_path 文件名一致，则复用该任务的目录与标题
    （覆盖原任务字幕），而不是以视频 ID 新建一个任务。
    """
    for task in list_tasks(base_dir):
        try:
            if Path(task.video_path).name == video_filename:
                return task
        except (TypeError, OSError):
            continue
    return None


@dataclass
class PipelineV2Result:
    task: TaskState
    elapsed_seconds: float = 0.0
    log: list[str] = field(default_factory=list)


def _log(log: list[str], msg: str, callback: Callable[[str], None] | None = None) -> None:
    log.append(msg)
    if callback:
        callback(msg)


def _check_cancel(cancel_event) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise PipelineCancelled()


def run_pipeline_v2(
    config: dict[str, Any],
    *,
    url: str = "",
    local_video: Path | None = None,
    use_demucs: bool = False,
    ass_template: str = "classic",
    skip_render: bool = True,
    skip_metadata: bool = True,
    progress_callback: Callable[[str], None] | None = None,
    cancel_event=None,
    download_progress_cb: Callable[[float], None] | None = None,
    transcribe_progress_cb: Callable[[float], None] | None = None,
    sections: str | None = None,
    quality: str | None = None,
) -> PipelineV2Result:
    """Run V2 pipeline; by default stops at review stage for WebUI."""
    start = time.time()
    log: list[str] = []
    base_output = Path(config.get("output", {}).get("base_dir", "./output"))
    dl_result = None  # 本地视频分支无下载结果，先初始化避免未定义引用
    _check_cancel(cancel_event)

    # Step 1: Download or use local
    if local_video:
        src = local_video.resolve()
        # 重跑已下载视频时：若文件名匹配已有任务，复用其目录与标题（覆盖而非新建）
        existing = _find_task_by_video(base_output, src.name)
        if existing is not None:
            work_dir = Path(existing.work_dir)
            title = existing.title
            _log(log, f"使用本地视频: {src.name}（覆盖已有任务: {title}）", progress_callback)
        else:
            work_dir = base_output / _safe_dirname(src.stem)
            title = src.stem
            _log(log, f"使用本地视频: {src.name}", progress_callback)
        work_dir.mkdir(parents=True, exist_ok=True)
        # 把本地视频落盘到任务目录：gradio 上传文件在临时目录（Temp\gradio\hash），
        # 会被定期清理，若不复制，task.video_path 指向失效路径 → 审校台视频无法预览
        video_path = work_dir / src.name
        if src != video_path:
            shutil.copy2(src, video_path)
    else:
        _log(log, "正在下载视频 (yt-dlp)...", progress_callback)
        temp_dir = base_output / "_download"
        dl_result = download_video(url, temp_dir, config, cancel_event=cancel_event, progress_cb=download_progress_cb, sections=sections, quality=quality)
        title = dl_result.title
        work_dir = base_output / _safe_dirname(title)
        work_dir.mkdir(parents=True, exist_ok=True)
        video_path = work_dir / dl_result.video_path.name
        if dl_result.video_path != video_path:
            # 重复下载同一视频时任务目录里已有同名文件，rename 会抛 FileExistsError，
            # 用 os.replace 原子覆盖（Windows/POSIX 通用）
            os.replace(dl_result.video_path, video_path)
        if dl_result.audio_path and dl_result.audio_path.exists():
            ap = work_dir / dl_result.audio_path.name
            if dl_result.audio_path != ap:
                os.replace(dl_result.audio_path, ap)
        _log(log, f"下载完成: {title}", progress_callback)

    _check_cancel(cancel_event)
    audio_path = work_dir / f"{video_path.stem}.wav"
    if not audio_path.exists():
        audio_path = video_path

    # Step 2: Demucs (optional)
    if use_demucs:
        _log(log, "人声分离中 (Demucs)...", progress_callback)
        demucs_dir = work_dir / "demucs"
        audio_path = separate_vocals(audio_path, demucs_dir, config)
        _log(log, "人声分离完成", progress_callback)

    # Step 3: Transcribe (with lyrics reference when available)
    metadata = dl_result.metadata if dl_result else None
    song = identify_song(metadata, title) if metadata or title else None
    lyrics = None
    if song:
        _log(log, f"识别歌曲: {song.artist} - {song.track}", progress_callback)
        lyrics = fetch_lyrics(
            song.artist,
            song.track,
            album=song.album,
            duration=(metadata.get("duration") if metadata else None),
            config=config,
        )
        if lyrics and lyrics.source == "synced":
            _log(log, "获取到官方歌词 (synced LRC)", progress_callback)
        elif lyrics and lyrics.source == "plain":
            _log(log, "获取到官方歌词 (plain)", progress_callback)
        else:
            _log(log, "未获取到歌词，使用纯转写", progress_callback)

    initial_prompt = build_initial_prompt(song, lyrics)
    _log(log, "语音转写中 (faster-whisper)...", progress_callback)
    english_srt = work_dir / "subtitles_en.srt"
    _check_cancel(cancel_event)
    entries = transcribe_audio(
        audio_path,
        english_srt,
        config,
        initial_prompt=initial_prompt,
        cancel_event=cancel_event,
        progress_cb=transcribe_progress_cb,
    )
    _log(log, f"转写完成: {len(entries)} 条字幕", progress_callback)

    # 歌词对齐：能拿到官方歌词就替换 whisper 文本（录音室走 LRC 时间戳，现场走 whisper 时间轴映射）
    if lyrics and lyrics.source == "synced" and song:
        aligned = align_lyrics_to_srt(
            lyrics,
            entries,
            is_live=song.is_live,
            audio_duration=(metadata.get("duration") if metadata else None),
        )
        if aligned is not entries:
            write_srt(english_srt, aligned)
            entries = aligned
            _log(
                log,
                f"歌词对齐完成: {len(aligned)} 条"
                + (" (现场版→时间轴映射)" if song.is_live else " (LRC 时间戳)"),
                progress_callback,
            )

    # Step 4: Translate
    _check_cancel(cancel_event)
    _log(log, "LLM 双语精翻中...", progress_callback)
    bilingual_srt = work_dir / "subtitles_bilingual.srt"
    bilingual_entries = translate_subtitles(entries, bilingual_srt, config, cancel_event=cancel_event)
    _log(log, "翻译完成", progress_callback)

    # Step 5: Generate ASS
    ass_path = work_dir / f"subtitles_{ass_template}.ass"
    write_ass(ass_path, bilingual_entries, ass_template)
    _log(log, f"ASS 字幕已生成 ({ass_template} 模板)", progress_callback)

    task = TaskState(
        id=_safe_dirname(title),
        title=title,
        work_dir=str(work_dir.resolve()),
        video_path=str(video_path.resolve()),
        english_srt=str(english_srt.resolve()),
        bilingual_srt=str(bilingual_srt.resolve()),
        ass_path=str(ass_path.resolve()),
        use_demucs=use_demucs,
        ass_template=ass_template,
        status="review",
    )
    task.save()

    output_video = work_dir / f"{video_path.stem}_bilingual.mp4"
    metadata_txt = work_dir / "bilibili_metadata.txt"

    if not skip_render:
        _check_cancel(cancel_event)
        _log(log, "视频压制中 (FFmpeg)...", progress_callback)
        render_video(video_path, ass_path, output_video, config, cancel_event=cancel_event)
        task.output_video = str(output_video.resolve())
        task.status = "rendered"
        task.save()
        _log(log, "压制完成", progress_callback)

    if not skip_metadata and not skip_render:
        _log(log, "生成 B 站元数据...", progress_callback)
        metadata = generate_metadata(title, bilingual_entries, metadata_txt, config)
        task.metadata = metadata
        task.metadata_txt = str(metadata_txt.resolve())
        task.save()
        _log(log, "元数据已保存", progress_callback)

    elapsed = time.time() - start
    _log(log, f"流水线完成，耗时 {elapsed / 60:.1f} 分钟", progress_callback)

    return PipelineV2Result(task=task, elapsed_seconds=elapsed, log=log)


def render_task(
    task: TaskState,
    config: dict[str, Any],
    ass_template: str | None = None,
    progress_callback: Callable[[str], None] | None = None,
    cancel_event=None,
) -> TaskState:
    """Render final video for a task after review."""
    work_dir = Path(task.work_dir)
    video_path = Path(task.video_path)
    bilingual_srt = Path(task.bilingual_srt)
    template = ass_template or task.ass_template

    entries = read_srt(bilingual_srt)
    ass_path = work_dir / f"subtitles_{template}.ass"
    write_ass(ass_path, entries, template, font_size=task.font_size)

    output_video = work_dir / f"{video_path.stem}_bilingual.mp4"
    if progress_callback:
        progress_callback("正在压制视频...")
    render_video(video_path, ass_path, output_video, config, cancel_event=cancel_event)

    metadata_txt = work_dir / "bilibili_metadata.txt"
    if config.get("llm", {}).get("api_key"):
        metadata = generate_metadata(task.title, entries, metadata_txt, config)
    else:
        # Reviewing local subtitles and rendering video do not need a remote LLM.
        metadata = {"title": task.title, **(task.metadata or {})}
        metadata_txt.write_text(
            metadata["title"] + "\n" + metadata.get("description", ""), encoding="utf-8"
        )

    task.ass_path = str(ass_path.resolve())
    task.output_video = str(output_video.resolve())
    task.metadata_txt = str(metadata_txt.resolve())
    task.metadata = metadata
    task.ass_template = template
    task.status = "rendered"
    task.save()
    return task


