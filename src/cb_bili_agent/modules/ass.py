"""ASS subtitle generation with style templates."""

from __future__ import annotations

import re
from pathlib import Path

from cb_bili_agent.utils.srt import SubtitleEntry, srt_time_to_ass

ASS_TEMPLATES: dict[str, str] = {
    "classic": """[Script Info]
Title: CB-BiliAgent Classic
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.601
PlayResX: 1920
PlayResY: 1080

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: CN_Main,Microsoft YaHei,{cn},&H004FD5FF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,2.5,0.5,2,20,20,100,1
Style: EN_Sub,Arial,{en},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,1.5,0.2,2,20,20,40,1
Style: Slang_Note,Microsoft YaHei,{note},&H00FFD38F,&H000000FF,&H001A1A1A,&H80000000,-1,0,0,0,100,100,0,0,1,2.0,0.0,8,30,30,55,1
""",
    "neon": """[Script Info]
Title: CB-BiliAgent Neon
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
PlayResX: 1920
PlayResY: 1080

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: CN_Main,Microsoft YaHei,{cn},&H0076E600,&H000000FF,&H00FF00FF,&H80000000,-1,0,0,0,100,100,0,0,1,3.0,1.0,2,20,20,100,1
Style: EN_Sub,Arial,{en},&H00FFE500,&H000000FF,&H000000FF,&H80000000,0,0,0,0,100,100,0,0,1,2.0,0.5,2,20,20,42,1
Style: Slang_Note,Microsoft YaHei,{note},&H00AB80FF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,2.0,0.0,8,30,30,58,1
""",
    "minimal": """[Script Info]
Title: CB-BiliAgent Minimal
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
PlayResX: 1920
PlayResY: 1080

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: CN_Main,Microsoft YaHei,{cn},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,1.5,0.0,2,20,20,95,1
Style: EN_Sub,Arial,{en},&H00C0C0C0,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,1.0,0.0,2,20,20,38,1
Style: Slang_Note,Microsoft YaHei,{note},&H00AAAAAA,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,1.0,0.0,8,30,30,50,1
""",
}

SLANG_NOTE_RE = re.compile(r"【注释:\s*(.+?)】")


def _split_bilingual(text: str) -> tuple[str, str, str | None]:
    """Split bilingual SRT text into (chinese, english, slang_note)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    chinese = lines[0] if lines else ""
    english = lines[1] if len(lines) > 1 else ""

    note_match = SLANG_NOTE_RE.search(chinese)
    note = note_match.group(1) if note_match else None
    chinese_clean = SLANG_NOTE_RE.sub("", chinese).strip()
    return chinese_clean, english, note


def entries_to_ass(
    entries: list[SubtitleEntry],
    template: str = "classic",
    font_size: float = 56.0,
) -> str:
    """Convert subtitle entries to ASS format with bilingual layers.

    font_size 是「1080p 基准下的中文字号」，英文≈0.6x、注释≈0.5x。
    前端预览按同一比例渲染，保证所见即所得。
    """
    cn = round(font_size)
    en = round(font_size * 0.6)
    note = round(font_size * 0.5)
    header = ASS_TEMPLATES.get(template, ASS_TEMPLATES["classic"]).format(cn=cn, en=en, note=note)
    events = ["[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]

    for entry in entries:
        start = srt_time_to_ass(entry.start)
        end = srt_time_to_ass(entry.end)
        cn, en, note = _split_bilingual(entry.text)

        if note:
            events.append(
                f"Dialogue: 0,{start},{end},Slang_Note,,0,0,0,,【注释: {note}】"
            )
        if cn:
            events.append(f"Dialogue: 0,{start},{end},CN_Main,,0,0,0,,{cn}")
        if en:
            events.append(f"Dialogue: 0,{start},{end},EN_Sub,,0,0,0,,{en}")

    return header + "\n".join(events) + "\n"


def write_ass(path: Path, entries: list[SubtitleEntry], template: str = "classic", font_size: float = 56.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(entries_to_ass(entries, template, font_size), encoding="utf-8-sig")
    return path
