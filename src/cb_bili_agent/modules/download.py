"""Video download module using yt-dlp."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cb_bili_agent.utils.cancel import PipelineCancelled
from cb_bili_agent.utils.config import project_root

_DL_PROGRESS_RE = re.compile(r"\[download\]\s+(\d+(?:\.\d+)?)%")


@dataclass
class DownloadResult:
    video_path: Path
    audio_path: Path | None
    title: str
    description: str
    metadata: dict[str, Any]


def _run_ytdlp(
    args: list[str],
    cancel_event=None,
    progress_cb=None,
) -> subprocess.CompletedProcess[str]:
    # --newline：让 yt-dlp 用 \n 输出进度（默认 \r 覆盖，按行读不到），便于实时解析百分比
    cmd = [sys.executable, "-m", "yt_dlp", "--encoding", "utf-8", "--newline", *args]
    # errors="replace": Windows 下 yt-dlp 可能输出 GBK 字节，严格 utf-8 解码会崩掉读取线程
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    result = {"stdout": "", "stderr": ""}

    def _read_stderr():
        # 下载进度在 stderr：逐行解析 [download] xx.x% 回传给 progress_cb
        for line in proc.stderr:
            result["stderr"] += line
            if progress_cb:
                m = _DL_PROGRESS_RE.search(line)
                if m:
                    try:
                        progress_cb(float(m.group(1)))
                    except ValueError:
                        pass

    def _read_stdout():
        for line in proc.stdout:
            result["stdout"] += line

    t1 = threading.Thread(target=_read_stderr, daemon=True)
    t2 = threading.Thread(target=_read_stdout, daemon=True)
    t1.start()
    t2.start()

    while proc.poll() is None:
        if cancel_event is not None and cancel_event.is_set():
            proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            raise PipelineCancelled()
        time.sleep(0.2)

    t1.join(timeout=3)
    t2.join(timeout=3)

    if proc.returncode != 0:
        raise RuntimeError(
            f"yt-dlp failed:\n{result['stderr'][-2000:] or result['stdout'][-2000:]}"
        )
    return subprocess.CompletedProcess(cmd, proc.returncode, result["stdout"], result["stderr"])


def _run_ytdlp_with_retry(
    args: list[str],
    cancel_event=None,
    progress_cb=None,
    *,
    max_retries: int = 2,
) -> subprocess.CompletedProcess[str]:
    """下载遇到 403/429（多为瞬时限流）时自动重试。

    YouTube 的 403 经常是一次性的——隔几秒再请求同一个地址就能过。
    自动重试 2 次（间隔 3s / 6s），省掉「失败 → 手动再点一次」的来回。
    """
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return _run_ytdlp(args, cancel_event, progress_cb=progress_cb)
        except PipelineCancelled:
            raise
        except RuntimeError as e:
            last_err = e
            transient = re.search(
                r"HTTP Error 40[39]|403 Forbidden|429|Too Many Requests", str(e)
            )
            if attempt < max_retries and transient:
                time.sleep(3 * (attempt + 1))
                continue
            raise
    raise last_err if last_err else RuntimeError("yt-dlp failed")


def _add_auth_args(args: list[str], dl_cfg: dict[str, Any]) -> None:
    """Append cookies / js-runtime / remote-components / proxy / POT args from config."""
    if cookies := dl_cfg.get("cookies_file"):
        args.extend(["--cookies", cookies])
    if cf_browser := dl_cfg.get("cookies_from_browser"):
        args.extend(["--cookies-from-browser", cf_browser])
    if js_runtimes := dl_cfg.get("js_runtimes"):
        args.extend(["--js-runtimes", js_runtimes])
    if remote_components := dl_cfg.get("remote_components"):
        args.extend(["--remote-components", remote_components])
    if proxy := dl_cfg.get("proxy"):
        args.extend(["--proxy", proxy])
    # PO Token（2026-09 起 YouTube 强制要求，不提供则媒体流一律 403）：
    # 指定 player_client + bgutil 脚本路径，由插件自动生成 GVS PO Token
    if player_client := dl_cfg.get("player_client"):
        args.extend(["--extractor-args", f"youtube:player_client={player_client}"])
    if pot_script := dl_cfg.get("pot_script_path"):
        pot_path = Path(pot_script)
        if not pot_path.is_absolute():
            pot_path = project_root() / pot_path
        if pot_path.exists():
            args.extend([
                "--extractor-args",
                f"youtubepot-bgutilscript:script_path={pot_path}",
            ])


def _format_for_quality(quality: str | None) -> str:
    """根据画质档位返回 yt-dlp format 表达式（默认最高画质）。"""
    q = (quality or "").strip()
    m = re.match(r"(\d+)\s*p", q, re.IGNORECASE)
    if m:
        h = m.group(1)
        return f"bestvideo[height<={h}][ext=mp4]+bestaudio[ext=m4a]/best[height<={h}]"
    return "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best"


def _require_output(result: subprocess.CompletedProcess, what: str) -> str:
    """取 yt-dlp stdout 的最后一行；为空时给出可诊断的报错。

    yt-dlp 在某些情况下会**退出码 0 但什么都不输出**（如内容被跳过、被静默拦截）。
    直接 `splitlines()[-1]` 会抛裸的 `IndexError: list index out of range`，
    完全看不出是哪个环节、因为什么失败——这里换成带 stderr 的明确报错。
    """
    lines = [ln for ln in (result.stdout or "").strip().splitlines() if ln.strip()]
    if not lines:
        tail = (result.stderr or "").strip()[-1200:] or "(stderr 为空)"
        raise RuntimeError(
            f"yt-dlp 没有输出{what}（退出码 {result.returncode}，但 stdout 为空）。\n"
            f"常见原因：请求被静默拦截 / 该视频受限 / 代理异常。stderr 末尾：\n{tail}"
        )
    return lines[-1]


def probe_video(url: str, config: dict[str, Any]) -> dict[str, Any]:
    """只解析视频元数据（不下载），返回 info dict（title/duration/formats）。"""
    dl_cfg = config.get("download", {})
    info_args = ["--dump-json", "--no-download", "--no-playlist", url]
    _add_auth_args(info_args, dl_cfg)
    info_result = _run_ytdlp(info_args)
    return json.loads(_require_output(info_result, "视频元数据"))


def download_video(
    url: str,
    output_dir: Path,
    config: dict[str, Any],
    cancel_event=None,
    progress_cb=None,
    sections: str | None = None,
    quality: str | None = None,
) -> DownloadResult:
    """Download video and extract audio using yt-dlp.

    progress_cb: 下载进度回调（接收 0~100 的百分比），只在真正下载视频那步调用。
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    dl_cfg = config.get("download", {})

    # 用视频ID作文件名（纯ASCII）：标题含 / 等字符时 yt-dlp 会转成 Unicode 斜杠，
    # subprocess 读取路径时该字符丢失导致与真实文件不匹配
    video_template = str(output_dir / "%(id)s.%(ext)s")
    info_args = ["--dump-json", "--no-download", "--no-playlist", url]
    _add_auth_args(info_args, dl_cfg)

    info_result = _run_ytdlp(info_args, cancel_event)
    info = json.loads(_require_output(info_result, "视频元数据"))
    title = info.get("title", "video")
    description = info.get("description", "") or ""

    download_args = [
        url,
        "-f", _format_for_quality(quality) if quality else dl_cfg.get("format", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best"),
        "--merge-output-format", dl_cfg.get("merge_format", "mp4"),
        "-o", video_template,
        "--no-playlist",
        "--write-info-json",
        "--print", "after_move:filepath",
    ]
    _add_auth_args(download_args, dl_cfg)
    if sections:
        # 只下载指定时间段（如 "02:53-04:20"），配合内置 ffmpeg 截取；空 = 下载整段
        download_args.extend(["--download-sections", f"*{sections.strip()}"])

    dl_result = _run_ytdlp_with_retry(download_args, cancel_event, progress_cb=progress_cb)
    try:
        video_path = Path(_require_output(dl_result, "下载后的文件路径"))
    except RuntimeError:
        # yt-dlp 偶发「退出码 0 但没打印 filepath」（如内容被跳过、文件已存在）：
        # 若目标文件其实已经生成，直接用它，别把这个任务判死
        guess = [
            p for p in sorted(output_dir.glob(f"{info.get('id', '')}.*"))
            if p.suffix.lower() in {".mp4", ".mkv", ".webm"}
        ]
        if not guess:
            raise
        video_path = guess[0]

    # Extract audio as WAV for whisper
    audio_path = output_dir / f"{video_path.stem}.wav"
    audio_args = [
        url,
        "-x",
        "--audio-format", "wav",
        "-o", str(output_dir / f"{video_path.stem}.%(ext)s"),
        "--no-playlist",
    ]
    _add_auth_args(audio_args, dl_cfg)
    if sections:
        # 音频提取同样只取片段：否则 yt-dlp 会重新下载整段音频转 wav，
        # 导致片段任务也生成 1GB+ 的 wav，Demucs 处理整段超长音频会失败
        audio_args.extend(["--download-sections", f"*{sections.strip()}"])

    _run_ytdlp_with_retry(audio_args, cancel_event)
    if not audio_path.exists():
        # yt-dlp may use different extension
        candidates = list(output_dir.glob(f"{video_path.stem}.*"))
        wav_candidates = [p for p in candidates if p.suffix.lower() in {".wav", ".m4a", ".mp3"}]
        audio_path = wav_candidates[0] if wav_candidates else None

    return DownloadResult(
        video_path=video_path,
        audio_path=audio_path,
        title=title,
        description=description,
        metadata=info,
    )
