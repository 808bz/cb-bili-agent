"""SRT subtitle parsing and writing utilities."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class SubtitleEntry:
    index: int
    start: str  # HH:MM:SS,mmm
    end: str
    text: str

    @property
    def timestamp_line(self) -> str:
        return f"{self.start} --> {self.end}"


TIMESTAMP_RE = re.compile(
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,4})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,4})"
)


def _normalize_ts(h: str, m: str, s: str, ms: str) -> str:
    """把捕获到的时间分量归一化成 HH:MM:SS,mmm。

    LLM 输出 SRT 常把毫秒写成 4 位（如 `,1000` 想表达 100ms）、或小时只写 1 位、
    或毫秒分隔符用点号。这里毫秒取前 3 位、不足补 0，小时/分钟/秒补足两位。
    """
    hh = int(h); mm = int(m); ss = int(s)
    ms3 = ms[:3].ljust(3, "0")
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms3}"


def parse_srt(content: str) -> list[SubtitleEntry]:
    """Parse SRT content into subtitle entries."""
    blocks = re.split(r"\n\s*\n", content.strip())
    entries: list[SubtitleEntry] = []

    for block in blocks:
        lines = block.strip().splitlines()
        if len(lines) < 3:
            continue
        try:
            index = int(lines[0].strip())
        except ValueError:
            continue
        match = TIMESTAMP_RE.match(lines[1].strip())
        if not match:
            continue
        h1, m1, s1, ms1, h2, m2, s2, ms2 = match.groups()
        start = _normalize_ts(h1, m1, s1, ms1)
        end = _normalize_ts(h2, m2, s2, ms2)
        text = "\n".join(lines[2:]).strip()
        entries.append(SubtitleEntry(index=index, start=start, end=end, text=text))

    return entries


def format_srt(entries: list[SubtitleEntry]) -> str:
    """Format subtitle entries as SRT string."""
    parts: list[str] = []
    for entry in entries:
        parts.append(str(entry.index))
        parts.append(entry.timestamp_line)
        parts.append(entry.text)
        parts.append("")
    return "\n".join(parts).strip() + "\n"


def entries_to_plain_text(entries: list[SubtitleEntry]) -> str:
    """Extract English/plain text from entries for LLM input."""
    lines: list[str] = []
    for entry in entries:
        lines.append(str(entry.index))
        lines.append(entry.timestamp_line)
        lines.append(entry.text)
        lines.append("")
    return "\n".join(lines)


def chunk_entries(
    entries: list[SubtitleEntry], chunk_size: int
) -> list[list[SubtitleEntry]]:
    """Split entries into chunks for batched LLM translation."""
    return [entries[i : i + chunk_size] for i in range(0, len(entries), chunk_size)]


def read_srt(path: Path) -> list[SubtitleEntry]:
    return parse_srt(path.read_text(encoding="utf-8"))


def write_srt(path: Path, entries: list[SubtitleEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_srt(entries), encoding="utf-8")


def seconds_to_srt_time(seconds: float) -> str:
    """Convert seconds to SRT timestamp HH:MM:SS,mmm."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def srt_time_to_seconds(ts: str) -> float:
    """Convert SRT timestamp to seconds."""
    h, m, rest = ts.split(":")
    s, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def srt_time_to_ass(ts: str) -> str:
    """Convert SRT timestamp to ASS format H:MM:SS.cc."""
    total_cs = int(round(srt_time_to_seconds(ts) * 100))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def entries_to_dataframe_rows(entries: list[SubtitleEntry]) -> list[list]:
    """Convert entries to Gradio Dataframe rows."""
    import re

    note_re = re.compile(r"【注释:\s*(.+?)】")
    rows = []
    for e in entries:
        lines = [ln.strip() for ln in e.text.splitlines() if ln.strip()]
        cn = lines[0] if lines else ""
        en = lines[1] if len(lines) > 1 else e.text
        note_match = note_re.search(cn)
        note = note_match.group(1) if note_match else ""
        cn_clean = note_re.sub("", cn).strip()
        rows.append([e.index, e.start, e.end, cn_clean, en, note])
    return rows


def dataframe_rows_to_entries(rows: list[list]) -> list[SubtitleEntry]:
    """Convert Gradio Dataframe rows back to subtitle entries."""
    entries: list[SubtitleEntry] = []
    for row in rows:
        if not row or len(row) < 5:
            continue
        idx, start, end, cn, en = row[0], row[1], row[2], row[3], row[4]
        note = row[5] if len(row) > 5 else ""
        cn_text = cn or ""
        if note:
            cn_text = f"{cn_text}【注释: {note}】".strip()
        text = cn_text
        if en:
            text = f"{cn_text}\n{en}" if cn_text else str(en)
        entries.append(
            SubtitleEntry(
                index=int(idx),
                start=str(start),
                end=str(end),
                text=text,
            )
        )
    return entries
