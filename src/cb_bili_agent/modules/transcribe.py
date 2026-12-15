"""Speech-to-text transcription using faster-whisper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cb_bili_agent.utils.cancel import PipelineCancelled
from cb_bili_agent.utils.srt import SubtitleEntry, seconds_to_srt_time, write_srt


def transcribe_audio(
    audio_path: Path,
    output_srt: Path,
    config: dict[str, Any],
    *,
    initial_prompt: str | None = None,
    word_timestamps: bool | None = None,
    cancel_event=None,
    progress_cb=None,
) -> list[SubtitleEntry]:
    """Transcribe audio file and write English SRT.

    initial_prompt: faster-whisper 热词上下文（歌曲名/艺人/歌词），提升歌曲识别准确率。
    word_timestamps: None → 读 config，默认 True（词级时间戳，供后续歌词对齐校准）。
    """
    from faster_whisper import WhisperModel

    tx_cfg = config.get("transcription", {})
    model_size = tx_cfg.get("model_size", "large-v3")
    device = tx_cfg.get("device", "auto")
    compute_type = tx_cfg.get("compute_type", "auto")
    language = tx_cfg.get("language", "en")
    beam_size = tx_cfg.get("beam_size", 5)
    vad_filter = tx_cfg.get("vad_filter", False)  # 音乐/唱歌会被 VAD 误滤，默认关闭
    if word_timestamps is None:
        word_timestamps = tx_cfg.get("word_timestamps", True)

    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    segments, info = model.transcribe(
        str(audio_path),
        language=language,
        beam_size=beam_size,
        vad_filter=vad_filter,
        word_timestamps=word_timestamps,
        initial_prompt=initial_prompt,
    )
    total_dur = getattr(info, "duration", None)

    entries: list[SubtitleEntry] = []
    for i, segment in enumerate(segments, start=1):
        if cancel_event is not None and cancel_event.is_set():
            raise PipelineCancelled()
        if progress_cb and total_dur:
            progress_cb(min(100.0, (segment.end / total_dur) * 100))
        text = segment.text.strip()
        if not text:
            continue
        entries.append(
            SubtitleEntry(
                index=i,
                start=seconds_to_srt_time(segment.start),
                end=seconds_to_srt_time(segment.end),
                text=text,
            )
        )

    write_srt(output_srt, entries)
    return entries
