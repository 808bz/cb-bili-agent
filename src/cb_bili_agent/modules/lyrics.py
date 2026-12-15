"""Lyrics retrieval and song-subtitle alignment.

解决歌曲转写错误多的核心模块：
- identify_song(): 从 yt-dlp metadata / 标题解析歌曲信息（艺人、曲名、是否现场）
- fetch_lyrics(): 从 LRCLIB 免费 API 抓取官方歌词（同步 LRC / 纯文本）
- parse_lrc(): 解析 LRC 时间戳
- build_initial_prompt(): 把歌词注入 faster-whisper 的 initial_prompt，提升识别准确率
- align_lyrics_to_srt(): 把官方歌词对齐成精确字幕（录音室走 LRC 时间戳，现场走 whisper 时间轴映射）
"""

from __future__ import annotations

import difflib
import json
import logging
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

from cb_bili_agent.utils.srt import SubtitleEntry, seconds_to_srt_time

logger = logging.getLogger(__name__)

# LRC 时间戳: [mm:ss.xx] / [mm:ss.xxx]
_LRC_TIME_RE = re.compile(r"\[(\d{1,2}):(\d{2})(?:[.:](\d{1,3}))?\]")

# 标题解析: "Artist - Track (Official Video)" 或 "Artist – Track"
_TITLE_RE = re.compile(
    r"^\s*(?P<artist>[^,|]+?(?:,\s*\w+)*?)\s*[-–—|]\s*(?P<track>.+?)\s*$"
)

# 曲名常见后缀（官方视频/音频等）
_TRACK_SUFFIX_RE = re.compile(
    r"(?:\s*[-–—|]\s*)?(?:\([^)]*\)|\[[^\]]*\])+", re.IGNORECASE
)

# feat. / ft. 及后面的合作艺人名（歌词搜索时去掉，避免 "Party ft. Usher" 匹配不到）
_FT_RE = re.compile(r"\s+(?:ft\.?|feat\.?)\s+.+$", re.IGNORECASE)

# hashtag（YouTube 标题常见 "#chrisbrown #london"），歌名解析时剥掉
_HASHTAG_RE = re.compile(r"\s*#\w+")

# 现场/演出标记（命中则视为现场版本）
DEFAULT_LIVE_MARKERS = ["live", "现场", "演唱", "concert", "tour", "acoustic"]


@dataclass
class SongInfo:
    artist: str | None = None
    track: str | None = None
    album: str | None = None
    is_live: bool = False


@dataclass
class LrcLine:
    start: float  # 秒
    text: str
    end: float | None = None


@dataclass
class LyricsResult:
    source: str  # "synced" | "plain" | "none"
    synced: list[LrcLine] | None
    plain: str | None
    artist: str | None
    track: str | None
    is_instrumental: bool = False


def identify_song(
    metadata: dict | None,
    title: str | None,
    *,
    live_markers: list[str] | None = None,
) -> SongInfo | None:
    """从 yt-dlp metadata 或标题识别歌曲信息。识别不出返回 None（不强猜）。"""
    markers = live_markers or DEFAULT_LIVE_MARKERS
    artist = track = album = None

    if metadata:
        artist = (
            metadata.get("artist")
            or (metadata.get("artists")[0] if isinstance(metadata.get("artists"), list) and metadata.get("artists") else None)
        )
        # 只取纯 track 字段，缺失时交给 title 解析（不要 fallback 到 title，
        # 否则 track 会变成完整标题含 artist 前缀，导致 "Chris Brown - Chris Brown - Party"）
        track = metadata.get("track")
        album = metadata.get("album")

    # 从标题解析 "Artist - Track (后缀)"，作为 metadata 缺失时的兜底
    if title:
        m = _TITLE_RE.match(title)
        if m:
            parsed_artist = m.group("artist").strip()
            parsed_track = m.group("track").strip()
            if not artist:
                artist = parsed_artist
            if not track:
                track = parsed_track

    if not track and title:
        track = title

    if not track:
        return None

    # 清理曲名后缀: "(Official Video)" / "[Official Audio]" / "ft. X" / "feat. X" 等
    track = _TRACK_SUFFIX_RE.sub("", track).strip() or track
    track = _FT_RE.sub("", track).strip() or track
    track = _HASHTAG_RE.sub("", track).strip() or track
    # 现场标题形如 "Ayo live performance London... 2025"：歌名是第一个现场标记前的部分，
    # 否则 track 会变成整段标题（含地点/年份），LRCLIB 搜不到 → 404。
    # 在第一个 live/现场/concert 等标记处截断。
    live_pat = r"\s+(?:" + "|".join(re.escape(m) for m in markers) + r")[\s\S]*$"
    truncated = re.sub(live_pat, "", track, flags=re.IGNORECASE).strip()
    if truncated:
        track = truncated
    if not artist:
        return None

    # 现场判定
    haystack = f"{title or ''} {track}".lower()
    is_live = any(mk in haystack for mk in markers) or bool(
        metadata and metadata.get("live")
    )

    return SongInfo(artist=artist, track=track, album=album, is_live=is_live)


def search_lyrics(
    artist: str | None = None,
    track: str | None = None,
    *,
    config: dict[str, Any] | None = None,
    limit: int = 10,
) -> list[dict]:
    """从 LRCLIB /search 模糊搜索歌词，返回候选列表（手动导入歌词用）。

    用户场景：现场/演唱会车识别失败时，手动搜某首歌的正确歌词导入编辑器。
    返回每一项：{artist, track, duration, synced(LRC文本), plain}。
    任何网络失败静默返回空列表。
    """
    cfg = (config or {}).get("lyrics", {})
    if not cfg.get("enabled", True):
        return []
    base_url = cfg.get("base_url", "https://lrclib.net/api")
    timeout = cfg.get("timeout_seconds", 10)
    user_agent = cfg.get("user_agent", "cb-bili-agent/2.0")

    params: dict[str, str] = {}
    if artist:
        params["artist_name"] = artist
    if track:
        params["track_name"] = track
    if not params:
        return []

    url = f"{base_url.rstrip('/')}/search?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        logger.warning("LRCLIB search 失败: %s", e)
        return []

    if not isinstance(data, list):
        return []

    out: list[dict] = []
    for item in data[:limit]:
        if item.get("instrumental"):
            continue
        synced = item.get("syncedLyrics")
        plain = item.get("plainLyrics")
        if not synced and not plain:
            continue
        out.append(
            {
                "artist": item.get("artistName"),
                "track": item.get("trackName"),
                "duration": item.get("duration"),
                "synced": synced,
                "plain": plain,
            }
        )
    return out


def fetch_lyrics(
    artist: str,
    track: str,
    *,
    album: str | None = None,
    duration: float | None = None,
    config: dict[str, Any] | None = None,
) -> LyricsResult | None:
    """从 LRCLIB 抓取官方歌词。任何失败都静默返回 None（降级纯 whisper）。

    LRCLIB: https://lrclib.net/api/get?artist_name=..&track_name=..
    免费、无需 token。404/超时/无网均不抛异常。
    """
    cfg = (config or {}).get("lyrics", {})
    if not cfg.get("enabled", True):
        return None

    base_url = cfg.get("base_url", "https://lrclib.net/api")
    timeout = cfg.get("timeout_seconds", 10)
    user_agent = cfg.get("user_agent", "cb-bili-agent/2.0")

    params = {"artist_name": artist, "track_name": track}
    if album:
        params["album_name"] = album
    if duration:
        params["duration"] = str(int(duration))

    url = f"{base_url.rstrip('/')}/get?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:  # 404 / 超时 / 无网 / JSON 异常 → 降级
        logger.warning("LRCLIB 歌词获取失败 (%s - %s): %s", artist, track, e)
        return None

    if data.get("instrumental"):
        return LyricsResult(
            source="none", synced=None, plain=None, artist=artist, track=track, is_instrumental=True
        )

    synced = data.get("syncedLyrics")
    plain = data.get("plainLyrics")
    if synced:
        return LyricsResult(
            source="synced", synced=parse_lrc(synced), plain=plain, artist=artist, track=track
        )
    if plain:
        return LyricsResult(source="plain", synced=None, plain=plain, artist=artist, track=track)
    return None


def parse_lrc(text: str) -> list[LrcLine]:
    """解析 LRC 文本为带秒级时间戳的行。忽略元数据标签、空行，去重排序。"""
    lines: list[LrcLine] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        matches = list(_LRC_TIME_RE.finditer(line))
        if not matches:
            continue
        content = _LRC_TIME_RE.sub("", line).strip()
        for m in matches:
            minute = int(m.group(1))
            second = int(m.group(2))
            frac_str = m.group(3)
            frac = 0.0
            if frac_str:
                frac = int(frac_str) / (1000 if len(frac_str) == 3 else 100)
            lines.append(LrcLine(start=minute * 60 + second + frac, text=content))
    lines.sort(key=lambda x: x.start)
    return lines


def _clean_plain_lyrics(text: str) -> str:
    """去掉 [Verse 1] / [Chorus] 等方括号段落标签，保留纯歌词。"""
    return re.sub(r"\[[^\]]*\]", "", text)


def _plain_from_synced(synced: list[LrcLine]) -> str:
    return "\n".join(ln.text for ln in synced if ln.text.strip())


def build_initial_prompt(
    song: SongInfo | None,
    lyrics: LyricsResult | None,
    *,
    max_chars: int = 1500,
) -> str | None:
    """构造 faster-whisper 的 initial_prompt：艺人 + 曲名 + 歌词，提升歌曲识别准确率。"""
    parts: list[str] = []
    if song:
        if song.artist:
            parts.append(song.artist)
        if song.track:
            parts.append(song.track)

    plain = None
    if lyrics and lyrics.plain:
        plain = lyrics.plain
    elif lyrics and lyrics.synced:
        plain = _plain_from_synced(lyrics.synced)
    if plain:
        cleaned = _clean_plain_lyrics(plain).strip()
        if cleaned:
            parts.append("Lyrics:")
            parts.append(cleaned[:max_chars])

    return "\n".join(parts) if parts else None


def _normalize(text: str) -> str:
    """对齐用文本归一化：小写、去标点、折叠空白。"""
    return re.sub(r"[^a-z0-9 ]", " ", text.lower())


def _calibrate_offset(
    lrc_lines: list[LrcLine],
    whisper_entries: list[SubtitleEntry],
    *,
    max_lines: int = 10,
    max_whisper: int = 30,
) -> float:
    """用前几行歌词与 whisper 前几段找最佳常数偏移（处理 re-upload 片头）。

    偏移在 1.5s~15s 才生效（上限防误校准到不同版本）。
    """
    if not lrc_lines or not whisper_entries:
        return 0.0
    sample = lrc_lines[:max_lines]
    pool = whisper_entries[:max_whisper]
    offsets: list[float] = []
    for line in sample:
        target = _normalize(line.text)
        if not target:
            continue
        best_ratio, best_start = 0.0, None
        for w in pool:
            ratio = difflib.SequenceMatcher(None, target, _normalize(w.text)).ratio()
            if ratio > best_ratio:
                best_ratio, best_start = ratio, _time_to_seconds(w.start)
        if best_ratio >= 0.5 and best_start is not None:
            offsets.append(best_start - line.start)
    if not offsets:
        return 0.0
    offsets.sort()
    med = offsets[len(offsets) // 2]
    return med if 1.5 <= abs(med) <= 15.0 else 0.0


def _time_to_seconds(ts: str) -> float:
    """SRT 时间戳 'HH:MM:SS,mmm' → 秒。"""
    h, m, rest = ts.split(":")
    s, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def align_synced_lyrics(
    lrc_lines: list[LrcLine],
    whisper_entries: list[SubtitleEntry],
    *,
    audio_duration: float | None = None,
    calibrate_offset: bool = True,
    keep_non_lyrics: bool = True,
) -> list[SubtitleEntry]:
    """策略1（录音室版）：用 LRC 官方时间戳直接生成 SRT，歌词文本 100% 准确。

    带常数偏移校准（re-upload 带片头时整体平移）；相邻 gap < 0.4s 合并行。
    keep_non_lyrics=True 时，把时间不在歌词覆盖范围内的 whisper 段
    （spoken intro / outro / 旁白）按原文本插回，保证字幕覆盖全程。
    """
    if not lrc_lines:
        return []
    offset = _calibrate_offset(lrc_lines, whisper_entries) if calibrate_offset else 0.0

    merged: list[tuple[float, float, str]] = []
    for i, line in enumerate(lrc_lines):
        start = line.start + offset
        if i + 1 < len(lrc_lines):
            end = lrc_lines[i + 1].start + offset - 0.1
        else:
            end = start + 6.0
            if audio_duration:
                end = min(end, audio_duration)
        if end < start + 0.8:
            end = start + 0.8
        if merged:
            prev_start, _prev_end, prev_text = merged[-1]
            # 行间距 < 0.8s 视为紧贴两行，合并避免字幕闪烁
            if start - prev_start < 0.8:
                merged[-1] = (prev_start, end, f"{prev_text}\n{line.text}")
                continue
        if line.text.strip():
            merged.append((start, end, line.text))

    result = [
        SubtitleEntry(
            index=i + 1,
            start=seconds_to_srt_time(s),
            end=seconds_to_srt_time(e),
            text=t,
        )
        for i, (s, e, t) in enumerate(merged)
    ]

    if keep_non_lyrics and whisper_entries:
        # 歌词覆盖的时间范围（加少量容差）
        covered = [
            (_time_to_seconds(e.start) - 0.3, _time_to_seconds(e.end) + 0.3)
            for e in result
        ]
        leftovers: list[tuple[float, SubtitleEntry]] = []
        for w in whisper_entries:
            ws = _time_to_seconds(w.start)
            if not any(a <= ws <= b for a, b in covered):
                leftovers.append((ws, w))
        for ws, w in sorted(leftovers, key=lambda x: x[0]):
            result.append(
                SubtitleEntry(
                    index=len(result) + 1,
                    start=w.start,
                    end=w.end,
                    text=w.text,
                )
            )

    result.sort(key=lambda e: _time_to_seconds(e.start))
    for i, e in enumerate(result, start=1):
        e.index = i
    return result


def align_lyrics_with_whisper(
    lrc_lines: list[LrcLine],
    whisper_entries: list[SubtitleEntry],
    *,
    threshold: float = 0.55,
    drop_unmatched: bool = True,
) -> list[SubtitleEntry]:
    """策略2（现场版）：用 whisper 时间轴 + 官方歌词文本映射对齐。

    现场表演偏差是逐行漂移而非常数偏移，只有文本映射能对上真实演唱时刻。
    未被匹配的 whisper 段（说话/欢呼）按原文本插回，不丢内容。
    """
    if not lrc_lines:
        return []

    matches: dict[int, tuple[float, float]] = {}
    lyric_idx = 0
    matched_count = 0

    for w in whisper_entries:
        w_text = _normalize(w.text)
        if not w_text:
            continue
        # 只在当前歌词指针的窗口内找最优匹配（保证单调推进）
        window = lrc_lines[lyric_idx : lyric_idx + 4]
        best_i, best_ratio = -1, 0.0
        for i, line in enumerate(window):
            ratio = difflib.SequenceMatcher(
                None, _normalize(line.text), w_text
            ).ratio()
            if ratio > best_ratio:
                best_i, best_ratio = i, ratio
        if best_i >= 0 and best_ratio >= threshold:
            target = lyric_idx + best_i
            start = _time_to_seconds(w.start)
            end = _time_to_seconds(w.end)
            if target in matches:
                s0, e0 = matches[target]
                matches[target] = (min(s0, start), max(e0, end))
            else:
                matches[target] = (start, end)
            lyric_idx = target + 1
            matched_count += 1

    if not matches:
        return []

    result: list[SubtitleEntry] = []
    for i, line in enumerate(lrc_lines):
        if i in matches:
            s, e = matches[i]
            result.append(
                SubtitleEntry(
                    index=len(result) + 1,
                    start=seconds_to_srt_time(s),
                    end=seconds_to_srt_time(e),
                    text=line.text,
                )
            )

    # 未被匹配的 whisper 段（说话/欢呼）插回，按时间整体排序
    matched_intervals = [matches[i] for i in matches]
    leftover = []
    for w in whisper_entries:
        ws = _time_to_seconds(w.start)
        if not any(a - 0.2 <= ws <= b + 0.2 for a, b in matched_intervals):
            leftover.append((ws, w))

    all_entries = list(result)
    for ws, w in sorted(leftover, key=lambda x: x[0]):
        entry = SubtitleEntry(
            index=len(all_entries) + 1,
            start=w.start,
            end=w.end,
            text=w.text,
        )
        all_entries.append(entry)

    if drop_unmatched:
        # 只保留有歌词匹配 + 有实质文本的说话段
        all_entries = [
            e for e in all_entries if e.text.strip() or _time_to_seconds(e.start) in matched_intervals
        ]

    all_entries.sort(key=lambda e: _time_to_seconds(e.start))
    for i, e in enumerate(all_entries, start=1):
        e.index = i
    return all_entries


def _lyrics_match_count(
    lrc_lines: list[LrcLine],
    whisper_entries: list[SubtitleEntry],
    *,
    threshold: float = 0.5,
    max_lines: int = 10,
) -> int:
    """统计 LRC 前若干行能在 whisper 段中匹配到歌词行的数量。

    用于兜底判断：若歌词行几乎匹配不到 whisper（数量过少），
    说明 LRC 是不同版本/内容不符 → 应切 whisper 时间轴映射。
    按行匹配而非按索引对比，避免视频 intro 旁白导致的误判。
    """
    pool = [(_normalize(w.text), w) for w in whisper_entries if _normalize(w.text)]
    if not pool:
        return 0
    matched = 0
    for line in lrc_lines[:max_lines]:
        target = _normalize(line.text)
        if not target:
            continue
        if any(
            difflib.SequenceMatcher(None, target, pt).ratio() >= threshold
            for pt, _ in pool
        ):
            matched += 1
    return matched


def align_lyrics_to_srt(
    lyrics: LyricsResult,
    whisper_entries: list[SubtitleEntry],
    *,
    is_live: bool = False,
    audio_duration: float | None = None,
    threshold: float = 0.55,
) -> list[SubtitleEntry]:
    """分发器：根据歌词来源与现场标记选择对齐策略。

    - source="none"/"plain" → 返回 whisper 结果（plain 只贡献 initial_prompt）
    - synced 且非 live → 策略1 LRC-direct
    - synced 且 live → 策略2 whisper-mapped
    - 兜底：策略1 前若干歌词行若在 whisper 中匹配极少（歌词版本不符）→ 切策略2
    """
    if not lyrics or lyrics.source != "synced" or not lyrics.synced:
        return whisper_entries

    if is_live:
        aligned = align_lyrics_with_whisper(
            lyrics.synced, whisper_entries, threshold=threshold
        )
        return aligned if aligned else whisper_entries

    aligned = align_synced_lyrics(
        lyrics.synced, whisper_entries, audio_duration=audio_duration
    )
    # 兜底：LRC 歌词行在 whisper 中匹配极少 → 歌词版本不符，切 whisper 时间轴映射
    if aligned and whisper_entries:
        matched = _lyrics_match_count(lyrics.synced, whisper_entries, threshold=0.5)
        if matched < 3:
            mapped = align_lyrics_with_whisper(
                lyrics.synced, whisper_entries, threshold=threshold
            )
            return mapped if mapped else aligned
    return aligned if aligned else whisper_entries
