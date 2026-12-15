"""Gradio WebUI for CB-BiliAgent V2.0."""

from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
import threading
import time
import traceback
from pathlib import Path

import gradio as gr

from cb_bili_agent.modules.bilibili_upload import upload_to_bilibili
from cb_bili_agent.modules.download import probe_video
from cb_bili_agent.modules.lyrics import (
    align_lyrics_to_srt,
    align_lyrics_with_whisper,
    build_initial_prompt,
    fetch_lyrics,
    identify_song,
    parse_lrc,
    search_lyrics,
)
from cb_bili_agent.modules.transcribe import transcribe_audio
from cb_bili_agent.modules.translate import translate_subtitles
from cb_bili_agent.pipeline_v2 import render_task, run_pipeline_v2
from cb_bili_agent.utils.cancel import PipelineCancelled
from cb_bili_agent.utils.config import load_config
from cb_bili_agent.utils.slang_rag import load_slang_db, save_slang_term
from cb_bili_agent.utils.srt import (
    SubtitleEntry,
    dataframe_rows_to_entries,
    entries_to_dataframe_rows,
    read_srt,
    seconds_to_srt_time,
    srt_time_to_seconds,
    write_srt,
)
from cb_bili_agent.utils.task_state import TaskState, task_choices

# 后台任务运行状态：task_key -> {cancel, status, stage, logs, title, work_dir}
_RUNNING: dict[str, dict] = {}
_RUNNING_LOCK = threading.Lock()
# probe 解析结果缓存：由 timer 渲染（绕开 gradio 6.25 click→output 结果回传 bug，
# 因为 timer 通道在浏览器里是稳定工作的）
_PROBE_RESULT = "<div style='color:#888;'>点「🔍 解析视频」后，标题/时长/清晰度会显示在这里</div>"
# 歌词搜索候选（手动导入歌词用）: 列表 of {artist, track, duration, synced, plain}
_LYRIC_CANDIDATES: list[dict] = []

SUBTITLE_HEADERS = ["#", "开始", "结束", "中文", "英文", "俚语注释"]
ASS_TEMPLATE_LABELS = {
    "classic": "经典黄白 (Classic)",
    "neon": "潮流荧光 (Neon)",
    "minimal": "极简黑白 (Minimal)",
}
TEMPLATE_CHOICES = list(ASS_TEMPLATE_LABELS.values())


def _template_key(value: str | None) -> str:
    """把模板 label（'潮流荧光 (Neon)'）、旧中文 key（'潮流荧光'）、或英文 key 统一映射到英文 key。"""
    if not value:
        return "classic"
    if value in ASS_TEMPLATE_LABELS:
        return value
    for key, label in ASS_TEMPLATE_LABELS.items():
        if value == label or label.startswith(value):
            return key
    return "classic"


def _get_output_dir() -> Path:
    cfg = load_config()
    return Path(cfg.get("output", {}).get("base_dir", "./output"))


def _refresh_task_dropdown() -> gr.Dropdown:
    choices = task_choices(_get_output_dir())
    values = [c[1] for c in choices]
    return gr.Dropdown(choices=choices, value=values[0] if values else None)


def _delete_task(work_dir: str | None):
    """删除选中任务（整个目录），并刷新任务列表。"""
    if not work_dir:
        # 未选择任务，或用户在 confirm 里点了取消 → 静默返回
        return _refresh_task_dropdown()
    try:
        path = Path(work_dir)
        if not path.exists():
            gr.Warning(f"任务不存在: {path.name}")
            return _refresh_task_dropdown()
        if path.resolve() == _get_output_dir().resolve():
            gr.Warning("拒绝删除 output 根目录")
            return _refresh_task_dropdown()
        shutil.rmtree(path)
        gr.Info(f"已删除: {path.name}")
        return _refresh_task_dropdown()
    except Exception as e:
        gr.Error(f"删除失败: {e}")
        return _refresh_task_dropdown()


def _cleanup_download_temp() -> None:
    """清理下载残留的 .part/.ytdl 临时文件（任务被暂停/删除后）。"""
    d = _get_output_dir() / "_download"
    if not d.exists():
        return
    for f in list(d.glob("*.part")) + list(d.glob("*.ytdl")) + list(d.glob("*.part-Frag*")):
        try:
            f.unlink()
        except OSError:
            pass


def _friendly_error(e: Exception) -> str:
    """把流水线异常翻译成用户能看懂的分类提示。

    原始错误（如 "Attempting to unlock cookies ERROR: ffmpeg exited with code ..."）
    里夹着插件正常日志和晦涩退出码，直接展示会误导用户以为 cookie 坏了。
    按已知失败模式分类，命中则返回「可操作的提示 + 原始错误」，方便排查。
    """
    raw = str(e)
    # 网络限流：YouTube 429/403，下载被暂时限制（403 也可能是账号风控）
    if re.search(r"HTTP Error 429|Too Many Requests", raw, re.I):
        return (
            "⚠️ YouTube 限流（429）：下载太频繁被暂时限制。换代理节点最快，或等 20-60 分钟再试。"
            f"（排查手册：下载故障排查手册.md → 2.3）详情：{raw}"
        )
    if re.search(r"HTTP Error 403|Error 403|Forbidden", raw, re.I):
        return (
            "⚠️ YouTube 拒绝下载（403）：已自动重试 2 次仍失败。"
            "① 该 IP/视频被限流 → 换代理节点最快，或等 20-60 分钟；"
            "② 若所有视频都失败 → PO Token 环境可能缺失，重跑 start_webui.ps1 可自动修复。"
            f"（排查手册：下载故障排查手册.md → 2.1 / 2.3）详情：{raw}"
        )
    # cookie 失效：需要重新登录 / 重导 cookie
    if re.search(r"cookies are no longer valid|cookies? .*invalid|Sign in to confirm|confirm you're not a bot", raw, re.I):
        return f"🔑 cookie 已失效：请重新登录 YouTube（Edge）后重启 WebUI。（手册 2.2）详情：{raw}"
    # ffmpeg 相关：多为「拉流被拒」，真正原因看上方日志的 403/429
    if re.search(r"ffmpeg exited with code|ffmpeg.*not found|ffprobe.*not found", raw, re.I):
        return (
            "🎬 ffmpeg 拉流失败（退出码本身不说明原因，真正原因看上方日志的 403/429）。"
            "最常见是 PO Token 缺失 → 重跑 start_webui.ps1 自动修复。"
            f"（排查手册：下载故障排查手册.md → 2.1 / 五）详情：{raw}"
        )
    # cookie 数据库读取失败：解锁插件失效
    if re.search(r"Could not copy Chrome cookie database|PermissionError.*[Cc]ookie", raw):
        return f"🔒 cookie 数据库读不了：解锁插件失效，重跑 start_webui.ps1 可自动修复。（手册 2.4）详情：{raw}"
    # 压制阶段：字幕路径里的特殊字符破坏 ffmpeg 滤镜表达式
    if re.search(r"No such filter|Filter not found|Error initializing filters", raw, re.I):
        return (
            "🎬 字幕烧录失败：视频标题里的特殊字符（单引号 / 逗号）破坏了 ffmpeg 滤镜路径。"
            "此问题已修复（字幕会先复制到安全路径），若仍出现请确认代码已更新。"
            f"（排查手册：下载故障排查手册.md → 2.8）详情：{raw}"
        )
    # 文件权限：多为系统目录 / 被占用文件
    if re.search(r"PermissionError|Permission denied", raw, re.I):
        return f"🔒 文件权限不足。详情：{raw}"
    return f"失败：{raw}"


def _run_task_bg(task_key: str, url: str, local_file: str | None, use_demucs: bool, template_key: str, sections: str | None = None, quality: str | None = None) -> None:
    """后台线程：跑整条 pipeline，写进度到 _RUNNING，供前端轮询显示。"""
    cfg = load_config()
    cancel_event = threading.Event()
    state = {
        "cancel": cancel_event,
        "status": "running",
        "stage": "准备中",
        "logs": [],
        "title": task_key,
        "work_dir": "",
    }
    with _RUNNING_LOCK:
        _RUNNING[task_key] = state

    def on_progress(msg: str, stage: str | None = None) -> None:
        state["logs"].append(msg)
        if stage:
            state["stage"] = stage
        elif msg:
            # 让阶段文字先显示（下载中/转写中/翻译中...），有百分比时再被覆盖
            state["stage"] = msg
        if len(state["logs"]) > 200:
            state["logs"] = state["logs"][-200:]

    def on_dl_pct(pct: float) -> None:
        state["stage"] = f"下载中 {pct:.0f}%"

    def on_tx_pct(pct: float) -> None:
        state["stage"] = f"转写中 {pct:.0f}%"

    try:
        result = run_pipeline_v2(
            cfg,
            url=url,
            local_video=Path(local_file) if local_file else None,
            use_demucs=use_demucs,
            ass_template=template_key,
            progress_callback=on_progress,
            cancel_event=cancel_event,
            download_progress_cb=on_dl_pct,
            transcribe_progress_cb=on_tx_pct,
            sections=sections,
            quality=quality,
        )
        state["status"] = "done"
        state["stage"] = "完成"
        state["title"] = result.task.title
        state["work_dir"] = result.task.work_dir
    except PipelineCancelled:
        state["status"] = "cancelled"
        state["stage"] = "已停止"
        _cleanup_download_temp()
    except Exception as e:
        state["status"] = "failed"
        state["stage"] = _friendly_error(e)
        state["logs"].append(f"完整错误: {e}")
        # 记录「出错位置」，并把完整堆栈落盘：下次报错能直接看到是哪一行
        # （之前只存 str(e)，像裸的 "list index out of range" 完全看不出出在哪）
        frames = traceback.extract_tb(e.__traceback__)
        if frames:
            f = frames[-1]
            state["logs"].append(f"出错位置: {Path(f.filename).name}:{f.lineno} → {f.name}()")
        try:
            err_dir = _get_output_dir() / "_errors"
            err_dir.mkdir(parents=True, exist_ok=True)
            log_file = err_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_error.log"
            log_file.write_text(
                f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                f"URL/视频: {url or local_file or task_key}\n"
                f"异常: {type(e).__name__}: {e}\n\n"
                f"{traceback.format_exc()}",
                encoding="utf-8",
            )
            state["logs"].append(f"完整堆栈已存: {log_file.name}")
        except Exception:
            pass


def _render_summary(current_wd: str = "") -> str:
    """任务列表摘要：优先显示进行中任务（含进度），无进行中任务则显示当前选中任务。"""
    label = "未选择任务"
    prog = ""
    # 优先显示进行中任务，让「正在下载的最新的任务」始终可见
    with _RUNNING_LOCK:
        running = list(_RUNNING.items())
    for key, st in running:
        if st.get("status") == "running":
            label = st.get("title", key)
            prog = f'<span class="cb-task-progress">⏳ {html.escape(st.get("stage", "准备中"))}</span>'
            break
    else:
        # 无进行中任务 → 显示当前选中任务
        if current_wd:
            for lbl, wd in task_choices(_get_output_dir()):
                if wd == current_wd:
                    label = lbl
                    break
            else:
                label = current_wd
    return f'<div class="cb-task-summary">当前任务：<b>{html.escape(label)}</b> {prog}</div>'


def _render_task_list(current_wd: str = "") -> str:
    """渲染任务列表 HTML：进行中（进度+暂停+删除）+ 已完成（删除叉）。"""
    parts: list[str] = []

    with _RUNNING_LOCK:
        running = list(_RUNNING.items())
    for key, st in running:
        status = st.get("status", "running")
        if status == "done":
            continue  # 已完成任务由下方 task_choices 列表展示，避免重复
        stage = st.get("stage", "准备中")
        if status == "failed":
            status_label = stage  # stage 含「失败: 具体原因」，完整展示
        else:
            status_label = {
                "running": stage,
                "cancelled": "已停止",
                "done": "完成",
            }.get(status, stage)
        last_log = st.get("logs", [None])[-1] or ""
        parts.append(
            '<div class="cb-task cb-task-running">'
            f'<div class="cb-task-head"><span class="cb-task-title">{html.escape(st.get("title", key))}</span>'
            f'<span class="cb-task-status">⏳ {html.escape(status_label)}</span></div>'
            f'<div class="cb-task-log">{html.escape(last_log)}</div>'
            '<div class="cb-task-actions">'
            f'<button data-action="pause" data-key="{html.escape(key)}">停止</button>'
            f'<button data-action="delete" data-key="{html.escape(key)}" data-work-dir="">删除</button>'
            "</div></div>"
        )

    for label, work_dir in task_choices(_get_output_dir()):
        cur_cls = " cb-task-current" if work_dir == current_wd else ""
        parts.append(
            f'<div class="cb-task cb-task-done{cur_cls}">'
            f'<span class="cb-task-title" data-action="select" data-key="" data-work-dir="{html.escape(work_dir)}" style="cursor:pointer;flex:1;">{html.escape(label)}</span>'
            f'<button data-action="delete" data-key="" data-work-dir="{html.escape(work_dir)}">✕</button>'
            "</div>"
        )

    if not parts:
        parts.append('<div class="cb-task-empty">暂无任务</div>')
    return '<div class="cb-task-list">' + "".join(parts) + "</div>"


def _task_cmd(cmd_json: str | None, current_wd: str = ""):
    """任务列表按钮命令：选中 / 暂停 / 删除。返回 (列表 HTML, 当前 work_dir)。"""
    try:
        cmd = json.loads(cmd_json or "{}")
    except (ValueError, TypeError):
        cmd = {}
    action = cmd.get("action")
    key = cmd.get("key") or ""
    work_dir = cmd.get("work_dir") or ""

    if action == "select" and work_dir:
        current_wd = work_dir  # 点任务标题 → 选中进审校台
    elif action == "pause" and key:
        with _RUNNING_LOCK:
            st = _RUNNING.get(key)
        if st and st.get("status") == "running":
            st["cancel"].set()
            st["stage"] = "正在停止..."
    elif action == "delete":
        if key:
            with _RUNNING_LOCK:
                st = _RUNNING.get(key)
            if st:
                st["cancel"].set()
                st["status"] = "cancelled"
                st["stage"] = "已删除"
        if work_dir:
            try:
                _delete_task(work_dir)
            except Exception:
                pass
            if work_dir == current_wd:
                current_wd = ""  # 删除的是当前选中任务，清空避免后续加载报错
        _cleanup_download_temp()

    return _render_task_list(current_wd), _render_summary(current_wd), current_wd


def _poll_tasks(current_wd: str = ""):
    """Timer 轮询：返回 (摘要 HTML, 任务列表 HTML, probe 结果 HTML)。"""
    return _render_summary(current_wd), _render_task_list(current_wd), _PROBE_RESULT


def _load_first_task():
    """启动时加载第一个已完成任务到审校台，返回 (work_dir, ...审校台字段)。"""
    choices = task_choices(_get_output_dir())
    wd = choices[0][1] if choices else ""
    return (wd,) + tuple(_load_task_for_review(wd))


def _load_task_for_review(work_dir: str | None):
    if not work_dir:
        return None, [], "", "", "", "", "", "", TEMPLATE_CHOICES[0], None, 56.0
    task = TaskState.load(work_dir)
    entries = read_srt(Path(task.bilingual_srt))
    rows = entries_to_dataframe_rows(entries)
    meta = task.metadata or {}
    tpl_key = _template_key(task.ass_template)
    font_size = float(getattr(task, "font_size", 56.0) or 56.0)
    return (
        _build_player_html(task.video_path, rows, tpl_key, font_size=font_size),
        rows,
        f"任务: {task.title} | 状态: {task.status}",
        meta.get("title", task.title),
        meta.get("description", ""),
        ", ".join(meta.get("tags", [])) if isinstance(meta.get("tags"), list) else "",
        meta.get("pinned_comment", ""),
        task.video_path,
        ASS_TEMPLATE_LABELS.get(tpl_key, TEMPLATE_CHOICES[0]),
        None,  # selected_row
        font_size,  # subtitle_size
    )


def _persist_rows(work_dir: str | None, rows) -> None:
    """把当前表格内容写回 bilingual_srt（自动保存入口，失败静默不打断主流程）。"""
    if not work_dir:
        return
    try:
        task = TaskState.load(work_dir)
        entries = dataframe_rows_to_entries(_rows_to_lists(rows))
        for i, e in enumerate(entries, start=1):
            e.index = i
        write_srt(Path(task.bilingual_srt), entries)
        task.status = "review"
        task.save()
    except Exception:
        pass


def _save_subtitle_edits(work_dir: str | None, rows: list):
    if not work_dir:
        return "请先选择任务"
    _persist_rows(work_dir, rows)
    return f"已保存 {len(_rows_to_lists(rows))} 条字幕"


def _on_table_change(rows, vp, tpl, show, sel, work_dir, font_size):
    """表格单元格编辑后自动落盘，并刷新播放器叠加层。"""
    _persist_rows(work_dir, rows)
    return _build_player_html(vp, rows, _template_key(tpl), show, sel, font_size)


def _apply_review_style(
    review_template: str | None,
    show_subs: bool,
    current_video: str | None,
    rows,
    work_dir: str | None,
    sel: int | None = None,
    font_size: float = 56.0,
):
    """审校台切换特效 / 显示开关时，更新播放器叠加层样式并同步 task.ass_template。"""
    key = _template_key(review_template)
    if work_dir:
        try:
            task = TaskState.load(work_dir)
            task.ass_template = key
            task.save()
        except Exception:
            pass
    return _build_player_html(current_video, _rows_to_lists(rows), key, show_subs, sel, font_size)


def _set_font_size(work_dir: str | None, font_size, current_video, rows, tpl, show, sel):
    """调节字号：持久化到 task.font_size 并刷新预览（前端预览与 ASS 压制共用同一参数）。"""
    fs = float(font_size or 56.0)
    if work_dir:
        try:
            task = TaskState.load(work_dir)
            task.font_size = fs
            task.save()
        except Exception:
            pass
    return _build_player_html(current_video, _rows_to_lists(rows), _template_key(tpl), show, sel, fs)


def _record_row(evt: gr.SelectData, vp, rows, tpl, show, font_size):
    """记录表格选中行的行索引，并刷新播放器（时间轴上高亮该行对应线段）。"""
    idx = evt.index if evt else None
    if isinstance(idx, (list, tuple)) and idx:
        idx = idx[0]
    else:
        idx = None
    return idx, _build_player_html(vp, _rows_to_lists(rows), _template_key(tpl), show, idx, font_size)


def _timeline_cmd(work_dir: str | None, cmd_json: str | None, rows, vp, tpl, show, sel, font_size):
    """时间轴事件入口：select 高亮某条字幕 / drag 回写开始结束时间到表格。"""
    rows_list = _rows_to_lists(rows)
    out_sel = sel if isinstance(sel, int) else -1
    try:
        cmd = json.loads(cmd_json or "{}")
    except (ValueError, TypeError):
        cmd = {}
    ctype = cmd.get("type")
    if ctype == "select":
        try:
            out_sel = int(cmd.get("i", -1))
        except (TypeError, ValueError):
            out_sel = -1
        if out_sel < 0 or out_sel >= len(rows_list):
            out_sel = -1
        player = _build_player_html(vp, rows_list, _template_key(tpl), show, out_sel, font_size)
        # select 只改选中态，不动表格数据 —— 用 gr.skip() 跳过 subtitle_table，
        # 否则表格重渲染会把前端加的高亮 class 冲掉
        return gr.skip(), out_sel, player
    elif ctype == "drag":
        for item in cmd.get("rows") or []:
            if len(item) < 3:
                continue
            try:
                idx = int(item[0])
                start_s = str(item[1])
                end_s = str(item[2])
            except (TypeError, ValueError):
                continue
            for r in rows_list:
                if len(r) and str(r[0]) == str(idx):
                    if len(r) < 3:
                        r.extend(["", "", ""])
                    r[1] = start_s
                    r[2] = end_s
                    break
        _persist_rows(work_dir, rows_list)  # 时间轴拖动后自动落盘
    elif ctype == "delete":
        indices = set()
        for it in cmd.get("indices") or []:
            try:
                indices.add(int(it))
            except (TypeError, ValueError):
                continue
        if indices:
            rows_list = [r for idx, r in enumerate(rows_list) if idx not in indices]
            for i, r in enumerate(rows_list, start=1):
                if len(r) > 0:
                    r[0] = i
            _persist_rows(work_dir, rows_list)  # 删除后自动落盘
        out_sel = -1
    if out_sel < 0 or out_sel >= len(rows_list):
        out_sel = -1
    player = _build_player_html(vp, rows_list, _template_key(tpl), show, out_sel, font_size)
    return rows_list, out_sel, player


def _renumber(rows) -> list[list]:
    """把字幕行第一列（编号）从 1 开始连续重排。"""
    rows_list = _rows_to_lists(rows)
    for i, r in enumerate(rows_list, start=1):
        if len(r) > 0:
            r[0] = i
    return rows_list


def _set_time_col(current_time: float, row: int | None, rows, col: int):
    """把视频当前时间填到选中行的「开始」(col=1) 或「结束」(col=2) 列。"""
    rows_list = _rows_to_lists(rows)
    if row is None or row < 0 or row >= len(rows_list):
        gr.Warning("请先在表格中点击选中一行")
        return rows_list, row
    ts = seconds_to_srt_time(float(current_time or 0))
    if len(rows_list[row]) <= col:
        rows_list[row].extend([""] * (col + 1 - len(rows_list[row])))
    rows_list[row][col] = ts
    return rows_list, row


def _insert_subtitle(current_time: float, row: int | None, rows):
    """在选中行下方插入一行新字幕，开始=当前视频时间、结束=+2 秒，编号自动重排。

    插入时自动顶开相邻字幕：若新字幕时间与前后字幕重叠，就把后面的字幕整体往后
    平移，保证时间轴不重叠（否则黄条会堆叠到一起、编号与时间错位）。
    """
    rows_list = _rows_to_lists(rows)
    t = float(current_time or 0)
    insert_at = (row + 1) if row is not None and row < len(rows_list) else len(rows_list)

    start = t
    end = t + 2.0

    # 顶开前面：新字幕 start 不能早于前一条的 end
    if insert_at > 0 and len(rows_list[insert_at - 1]) > 2:
        try:
            prev_end = srt_time_to_seconds(str(rows_list[insert_at - 1][2]))
            if start < prev_end:
                start = prev_end + 0.05
                end = start + 2.0
        except (ValueError, IndexError):
            pass

    # 顶开后面：新字幕 end 不能晚于后一条的 start，否则整体后移后面的字幕
    if insert_at < len(rows_list) and len(rows_list[insert_at]) > 1:
        try:
            nxt_start = srt_time_to_seconds(str(rows_list[insert_at][1]))
            if end > nxt_start:
                shift = end + 0.05 - nxt_start
                for r in rows_list[insert_at:]:
                    if len(r) > 2:
                        s = srt_time_to_seconds(str(r[1]))
                        e = srt_time_to_seconds(str(r[2]))
                        r[1] = seconds_to_srt_time(s + shift)
                        r[2] = seconds_to_srt_time(e + shift)
        except (ValueError, IndexError):
            pass

    new_row = [0, seconds_to_srt_time(start), seconds_to_srt_time(end), "", "", ""]
    rows_list.insert(insert_at, new_row)
    return _renumber(rows_list), insert_at


def _probe_video(url: str):
    """解析视频链接：返回标题 / 时长 / 可用清晰度（不下载）。"""
    global _PROBE_RESULT
    if not url:
        _PROBE_RESULT = "请先输入视频链接"
        return _PROBE_RESULT
    print("[probe] start", flush=True)
    try:
        cfg = load_config()
        print("[probe] calling probe_video...", flush=True)
        info = probe_video(url.strip(), cfg)
        print("[probe] ok, duration =", info.get("duration"), flush=True)
        title = info.get("title", "")
        dur = info.get("duration") or 0
        if dur:
            h = int(dur // 3600)
            m = int(dur % 3600 // 60)
            s = int(dur % 60)
            dur_str = f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
        else:
            dur_str = "未知"
        heights = sorted({f.get("height") for f in info.get("formats", []) if f.get("height")}, reverse=True)
        qual = "、".join(f"{h}p" for h in heights) if heights else "未知"
        result = (
            f"<div style='line-height:1.8;'>"
            f"标题：<b>{html.escape(title)}</b><br>"
            f"时长：{dur_str}（{dur} 秒）<br>"
            f"可用清晰度：{html.escape(qual)}"
            f"</div>"
        )
        _PROBE_RESULT = result  # 由 timer 通道兜底渲染
        gr.Info(f"解析完成: {title}（时长 {dur_str}）")
        return result
    except Exception as e:
        print("[probe] error:", repr(e), flush=True)
        _PROBE_RESULT = f"❌ 解析失败: {e}"
        return _PROBE_RESULT


def _lrc_lines_to_entries(lines, offset: float = 0.0) -> list[SubtitleEntry]:
    """把 parse_lrc 的行转成英文 SubtitleEntry（中文由后续翻译填充）。

    offset: 整体平移秒数。现场版歌曲在视频里从非 0 位置开始唱，官方 LRC 时间戳
    是从 0 起算的录音室版节奏，加 offset 把整段歌词平移到现场真实位置。
    """
    entries: list[SubtitleEntry] = []
    for i, ln in enumerate(lines):
        text = (ln.text or "").strip()
        if not text:
            continue
        start = ln.start + offset
        # 用下一句的时间戳（同样加 offset）作为结束，保证逐句衔接不重叠；
        # 最后一句无下一句，兜底 6 秒
        if i + 1 < len(lines):
            end = lines[i + 1].start + offset - 0.1
        else:
            end = start + 6.0
        if end <= start:
            end = start + 2.0
        entries.append(SubtitleEntry(
            index=i + 1,
            start=seconds_to_srt_time(start),
            end=seconds_to_srt_time(end),
            text=text,
        ))
    return entries


def _search_lyrics(artist: str, track: str):
    """手动搜索歌词，返回候选给下拉框（存到全局供导入用）。"""
    global _LYRIC_CANDIDATES
    candidates = search_lyrics(artist, track, config=load_config())
    _LYRIC_CANDIDATES = candidates
    if not candidates:
        return gr.update(choices=[], value=None), "没有匹配的歌词，检查歌名/歌手"
    labels = [f"{c['artist']} - {c['track']} ({c['duration']}s)" for c in candidates]
    return gr.update(choices=labels), f"搜到 {len(labels)} 个候选，选一个导入"


def _build_lyric_selector(lines, duration: float = 0) -> str:
    """生成歌词范围选择器 HTML：上方迷你时间轴(黄条) + 下方歌词清单(可勾选)。

    每句歌词一个带复选框的行(显示时间+文本)，拖黄条范围自动勾选圈住的句子，
    也可手动勾选/取消单句；导入只取勾选的行。解决「现场只唱后半段/跳段」：
    不用导整首再一行行删。
    """
    # 和 _lrc_lines_to_entries 一样跳过空文本行，保证 JS 里的索引和 Python 端 entries 一一对应
    payload = [
        {"s": round(ln.start, 2), "e": round(ln.end or ln.start + 2, 2), "t": ln.text[:80]}
        for ln in lines if (ln.text or "").strip()
    ]
    data = html.escape(json.dumps(payload, ensure_ascii=False), quote=True)
    dur = max(float(duration or 0), max((p["e"] for p in payload), default=0))
    if dur <= 0:
        dur = max(1.0, payload[-1]["s"] + 6 if payload else 1.0)
    return (
        '<div id="cb-lyric-sel" data-lines="' + data + '" data-dur="' + str(dur) + '">'
        '<div class="cb-lyric-sel-hint" style="font-size:12px;color:#888;margin:2px 0;">拖两端手柄圈住要导入的段落（下方歌词会自动勾选），也可直接勾选/取消某一句；双击复位全选。</div>'
        '<div class="cb-lyric-tl" style="position:relative;height:36px;background:rgba(0,0,0,0.08);border-radius:6px;overflow:hidden;touch-action:none;cursor:default;"></div>'
        '<div class="cb-lyric-range-info" style="margin-top:4px;font-size:12px;color:#888;"></div>'
        '<div class="cb-lyric-list" style="margin-top:6px;max-height:180px;overflow-y:auto;border:1px solid rgba(0,0,0,0.12);border-radius:6px;"></div>'
        "</div>"
    )


def _preview_lyric(label: str | None):
    """候选选中后，把官方 LRC 渲染成可拖范围选择的迷你时间轴。"""
    if not label:
        return _build_lyric_selector([], 0), "请先搜索并选一个歌词候选"
    cand = next(
        (c for c in _LYRIC_CANDIDATES if label.startswith(f"{c.get('artist')} - {c.get('track')}")),
        None,
    )
    if not cand or not cand.get("synced"):
        return _build_lyric_selector([], 0), "该候选没有同步歌词(LRC)"
    lines = parse_lrc(cand["synced"])
    lines = [ln for ln in lines if (ln.text or "").strip()]  # 和导入端一致：跳过空文本行
    return _build_lyric_selector(lines, cand.get("duration") or 0), f"共 {len(lines)} 行，拖两端圈范围或直接勾选，双击复位全选"


def _import_lyric(work_dir: str | None, label: str | None, start_time: str | None = None, range_cmd: str | None = None):
    """把选中的歌词候选「追加」到当前任务的字幕编辑器。

    start_time: 可选起点时间（如 3:20），把官方 LRC 时间戳整体平移到现场位置。
    追加模式：新歌词翻译后接到已有字幕后面，按时间排序重编号，不覆盖已有内容，
    方便串烧/多首视频逐首导入（先导 Ayo@0:00，再导第二首@3:32）。
    """
    if not work_dir:
        return [], gr.skip(), "请先在列表选中一个任务"
    if not label:
        return [], gr.skip(), "请先搜索并选一个歌词候选"
    cand = next((c for c in _LYRIC_CANDIDATES if label.startswith(f"{c.get('artist')} - {c.get('track')}")), None)
    if not cand:
        return [], gr.skip(), "未找到匹配的歌词候选"
    if not cand.get("synced"):
        return [], gr.skip(), "该候选没有同步歌词(LRC)，无法导入带时间轴的字幕"
    try:
        lines = parse_lrc(cand["synced"])
        # 和选择器一致：跳过空文本行，保证索引一一对应
        lines = [ln for ln in lines if (ln.text or "").strip()]
        offset = _parse_time(start_time) if start_time else 0.0

        # 歌词范围过滤：JS 选择器回传勾选行的索引（官方 LRC 顺序，未加 offset），
        # 只保留勾选的行，跳过现场跳过的段落（如只唱后半段 / 中间跳过一段）
        if range_cmd:
            try:
                rc = json.loads(range_cmd)
                idx = rc.get("indices")
                if isinstance(idx, list) and idx:
                    pick = set(int(i) for i in idx if str(i).lstrip("-").isdigit())
                    lines = [ln for i, ln in enumerate(lines) if i in pick]
            except (ValueError, TypeError, json.JSONDecodeError):
                pass

        entries = _lrc_lines_to_entries(lines, offset)
        if not entries:
            return [], gr.skip(), "所选歌词范围为空白，换一个范围"

        # ── 时间轴归一化（核心：让选中歌词落进视频时长内）──
        # 用户圈了官方 3:00 起的段落、视频只有 2 分钟 → 原样导入会在时间轴上看不见。
        # 规则：选中最左那句 = 起点（填了 start_time 就用它，没填用 0:00），
        # 平移量 = target - 最左官方时间；若整体仍超出视频末尾，把最后一句压到视频末尾、
        # 前面的保持相对间隔往前排（按原歌词演唱间隔）。
        task = TaskState.load(work_dir)
        cfg = load_config()
        anchor = min(ln.start for ln in lines)  # 选中范围最左的官方时间（秒）
        target = offset if start_time else 0.0  # 没填起点 → 落到 0:00 保证可见
        shift = target - anchor
        for e in entries:
            e.start = seconds_to_srt_time(srt_time_to_seconds(e.start) + shift)
            e.end = seconds_to_srt_time(srt_time_to_seconds(e.end) + shift)

        video_dur = _video_duration_seconds(task)
        if video_dur is not None:
            last_end = srt_time_to_seconds(entries[-1].end)
            if last_end > video_dur:
                # 最后一句压到视频末尾，前面保持相对间隔往前移
                squeeze = last_end - video_dur
                starts = [srt_time_to_seconds(e.start) for e in entries]
                ends = [srt_time_to_seconds(e.end) for e in entries]
                # 整体压缩：线性映射 [starts[0], last_end] → [starts[0], video_dur]
                span_orig = last_end - starts[0]
                span_new = video_dur - starts[0]
                if span_orig > 0 and span_new > 0:
                    for i, e in enumerate(entries):
                        e.start = seconds_to_srt_time(starts[0] + (starts[i] - starts[0]) * span_new / span_orig)
                        e.end = seconds_to_srt_time(starts[0] + (ends[i] - starts[0]) * span_new / span_orig)
                else:
                    # 兜底：整体往前挪，最后一句贴视频末尾
                    for i, e in enumerate(entries):
                        e.start = seconds_to_srt_time(srt_time_to_seconds(e.start) - squeeze)
                        e.end = seconds_to_srt_time(srt_time_to_seconds(e.end) - squeeze)

        # 读已有双语字幕（追加模式下保留），空则视为首次导入
        existing: list[SubtitleEntry] = []
        if Path(task.bilingual_srt).exists():
            existing = read_srt(Path(task.bilingual_srt))

        # 翻译新歌词（写到临时文件，避免覆盖 bilingual_srt，合并后再写回）
        tmp = Path(task.work_dir) / "_import_tmp.srt"
        new_bilingual = translate_subtitles(entries, tmp, cfg)

        merged = existing + new_bilingual
        merged.sort(key=lambda e: srt_time_to_seconds(e.start))
        for i, e in enumerate(merged, start=1):
            e.index = i
        write_srt(Path(task.bilingual_srt), merged)

        rows = entries_to_dataframe_rows(merged)
        task.status = "review"
        task.save()
        player = _build_player_html(
            task.video_path, rows, _template_key(task.ass_template),
            font_size=float(getattr(task, "font_size", 56.0)),
        )
        tip = f"（已平移到 {start_time}）" if offset else ""
        return rows, player, f"✅ 已追加 {len(new_bilingual)} 行歌词{tip}，当前共 {len(merged)} 行"
    except Exception as e:
        return [], gr.skip(), f"❌ 导入失败: {e}"


def _audio_path_for(task: TaskState) -> Path:
    """返回任务用于转写的音频：优先用 demucs 分离的人声，其次原 wav，最后视频。"""
    wd = Path(task.work_dir)
    demucs = wd / "demucs" / "vocals.wav"
    if demucs.exists():
        return demucs
    wav = wd / f"{Path(task.video_path).stem}.wav"
    if wav.exists():
        return wav
    return Path(task.video_path)


def _ffprobe_path() -> str:
    """定位 ffprobe 可执行文件：优先项目内置 tools/ffmpeg，其次系统 PATH。"""
    builtin = list(Path(r"tools/ffmpeg").rglob("ffprobe.exe"))
    if builtin:
        return str(builtin[0])
    return shutil.which("ffprobe") or "ffprobe"


def _video_duration_seconds(task: TaskState) -> float | None:
    """用 ffprobe 拿视频时长（秒），拿不到返回 None。"""
    try:
        r = subprocess.run(
            [_ffprobe_path(), "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", task.video_path],
            capture_output=True, text=True, timeout=30,
        )
        if r.returncode == 0 and r.stdout.strip():
            return float(r.stdout.strip())
    except Exception:
        pass
    return None


def _redetect_subtitles(work_dir: str | None):
    """重新生成字幕：识别歌曲 → LRCLIB 官方歌词 → 对齐时间轴 → 汉化。

    优先用官方歌词（识别准），能拿到就替换 whisper 文本；现场/串烧视频里
    官方歌词覆盖不到的歌段（如第二首、说话/欢呼）自动保留 whisper 识别，
    保证两首都能显示，时间轴完整。这才是"重新检测"该有的行为，而不是纯听写。
    """
    if not work_dir:
        return gr.skip(), gr.skip(), "请先选择任务"
    try:
        task = TaskState.load(work_dir)
        cfg = load_config()
        audio = _audio_path_for(task)
        if not audio.exists():
            return gr.skip(), gr.skip(), f"找不到音频: {audio}"

        # 识别歌曲（从标题 / metadata）
        song = identify_song(task.metadata or None, task.title)
        lyrics = None
        if song and song.track:
            lyrics = fetch_lyrics(
                song.artist, song.track,
                album=song.album, config=cfg,
            )
        initial_prompt = build_initial_prompt(song, lyrics) if song or lyrics else None

        # whisper 转写整段（含所有歌曲 + 说话段）
        entries = transcribe_audio(
            audio, Path(task.english_srt), cfg,
            initial_prompt=initial_prompt,
        )
        msg = f"识别出 {len(entries)} 句"

        # 官方歌词对齐（能拿到就用官方文本替换 whisper）
        if lyrics and lyrics.source == "synced" and song:
            aligned = align_lyrics_to_srt(lyrics, entries, is_live=song.is_live)
            if aligned and aligned is not entries:
                entries = aligned
                write_srt(Path(task.english_srt), aligned)
                msg = f"用官方歌词 {len(lyrics.synced)} 行对齐（{song.artist} - {song.track}）"

        bilingual_entries = translate_subtitles(entries, Path(task.bilingual_srt), cfg)
        rows = entries_to_dataframe_rows(bilingual_entries)
        task.status = "review"
        task.save()
        player = _build_player_html(
            task.video_path, rows, _template_key(task.ass_template),
            font_size=float(getattr(task, "font_size", 56.0)),
        )
        return rows, player, f"✅ 重新检测完成：{msg}，已汉化 {len(rows)} 条双语字幕"
    except Exception as e:
        return gr.skip(), gr.skip(), f"❌ 重新检测失败: {e}"


def _parse_time(t: str) -> float | None:
    """解析用户填的起点时间，支持 "3:20"(mm:ss)、"1:03:20"(h:mm:ss)、纯秒 "200"。"""
    s = str(t or "").strip()
    if not s:
        return None
    try:
        if ":" in s:
            parts = s.split(":")
            if len(parts) == 2:
                return int(parts[0]) * 60 + float(parts[1])
            if len(parts) == 3:
                return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
            return None
        return float(s)
    except (ValueError, TypeError):
        return None


def _align_segments(work_dir: str | None, seg_rows) -> tuple:
    """分段对齐：每段 = [歌手, 歌名, 起点时间]，逐段用官方歌词对齐到 whisper 时间轴。

    解决串烧/多首视频：标题只能识别第一首，第二首及之后的歌没有官方歌词来源，
    纯 whisper 听写又错得离谱。这里让用户手动指定每首歌 + 起点，系统对每段：
    whisper 整段转写拿时间轴 → 该段时间范围切出 whisper 段 → LRCLIB 官方歌词
    → align_lyrics_with_whisper 把官方歌词对齐到该段 → 合并各段 → 汉化替换。
    """
    if not work_dir:
        return gr.skip(), gr.skip(), "请先选择任务"
    segs = _rows_to_lists(seg_rows)
    segs = [r for r in segs if r and (r[0] or r[1] or r[2])]
    if not segs:
        return gr.skip(), gr.skip(), "请先填分段（每行：歌手、歌名、起点时间）"
    try:
        task = TaskState.load(work_dir)
        cfg = load_config()
        audio = _audio_path_for(task)
        if not audio.exists():
            return gr.skip(), gr.skip(), f"找不到音频: {audio}"

        # 纯 whisper 转写整段，拿完整真实时间轴（文本是听写结果，只用来做时间锚点）
        entries = transcribe_audio(audio, Path(task.english_srt), cfg)

        # 解析每段 [artist, track, start]
        parsed: list[tuple[str, str, float]] = []
        for i, r in enumerate(segs):
            artist = str(r[0] or "").strip()
            track = str(r[1] or "").strip()
            start = _parse_time(r[2] if len(r) > 2 else "")
            if not track or start is None:
                return gr.skip(), gr.skip(), f"第 {i+1} 段信息不完整（需歌名 + 起点时间）"
            parsed.append((artist, track, start))

        # 按起点排序
        parsed.sort(key=lambda x: x[2])

        import re
        def _s(ts: str) -> float:
            return srt_time_to_seconds(ts)

        merged: list = []
        for idx, (artist, track, start) in enumerate(parsed):
            end = parsed[idx + 1][2] if idx + 1 < len(parsed) else 10**9
            seg_w = [e for e in entries if start <= _s(e.start) < end]
            cands = search_lyrics(artist or None, track, config=cfg)
            cand = next((c for c in cands if c.get("synced")), None)
            if cand is None or not seg_w:
                # 该段拿不到官方歌词或无 whisper 段 → 保留 whisper 原文，不丢内容
                merged.extend(seg_w)
                continue
            lines = parse_lrc(cand["synced"])
            aligned = align_lyrics_with_whisper(lines, seg_w)
            if aligned:
                merged.extend(aligned)
            else:
                merged.extend(seg_w)

        if not merged:
            return gr.skip(), gr.skip(), "对齐结果为空"

        merged.sort(key=lambda e: _s(e.start))
        for i, e in enumerate(merged, start=1):
            e.index = i
        write_srt(Path(task.english_srt), merged)
        bilingual_entries = translate_subtitles(merged, Path(task.bilingual_srt), cfg)
        rows = entries_to_dataframe_rows(bilingual_entries)
        task.status = "review"
        task.save()
        player = _build_player_html(
            task.video_path, rows, _template_key(task.ass_template),
            font_size=float(getattr(task, "font_size", 56.0)),
        )
        return rows, player, f"✅ 分段对齐完成：{len(parsed)} 段、共 {len(rows)} 条双语字幕"
    except Exception as e:
        return gr.skip(), gr.skip(), f"❌ 分段对齐失败: {e}"


def _run_new_task(url: str, local_file, use_demucs: bool, template: str, sections_start: str | None = None, sections_end: str | None = None, quality: str | None = None):
    if not url and local_file is None:
        return "请输入 URL 或上传本地视频", _render_summary(""), _render_task_list()

    template_key = _template_key(template)

    if local_file is not None:
        task_key = Path(local_file).name
        task_label = f"本地视频: {task_key}"
    else:
        task_key = url.strip()
        task_label = f"下载: {task_key}"

    # 片段：开始/结束都填了才截段，否则下整段（中间的横杠由系统拼，用户不用输）
    sections = None
    if sections_start and sections_end:
        sections = f"{sections_start.strip()}-{sections_end.strip()}"

    threading.Thread(
        target=_run_task_bg,
        args=(task_key, url.strip() if url else "", local_file, use_demucs, template_key, sections, quality),
        daemon=True,
    ).start()

    return (
        f"✅ 已开始处理（见上方任务列表实时进度）：{task_label}",
        _render_summary(""),
        _render_task_list(),
    )


def _render_and_export(work_dir: str | None, template: str, rows):
    if not work_dir:
        return "请先选择任务", None, "", "", "", ""
    cfg = load_config()
    template_key = _template_key(template)
    try:
        _persist_rows(work_dir, rows)  # 压制前先把当前表格字幕落盘，避免压制用旧字幕
        task = TaskState.load(work_dir)
        task = render_task(task, cfg, ass_template=template_key)
        meta = task.metadata
        return (
            f"✅ 压制完成: {task.output_video}",
            task.output_video,
            meta.get("title", task.title),
            meta.get("description", ""),
            ", ".join(meta.get("tags", [])) if isinstance(meta.get("tags"), list) else "",
            meta.get("pinned_comment", ""),
        )
    except Exception as e:
        return f"❌ 压制失败: {e}", None, "", "", "", ""


def _upload_bilibili(
    work_dir: str | None, title: str, desc: str, tags: str, video_path: str | None
):
    if not work_dir or not video_path:
        return "请先完成压制并选择任务"
    cfg = load_config()
    tag_list = [t.strip() for t in tags.split(",") if t.strip()]
    try:
        result = upload_to_bilibili(
            Path(video_path),
            title=title,
            description=desc,
            tags=tag_list,
            config=cfg,
        )
        task = TaskState.load(work_dir)
        task.status = "published"
        task.save()
        return f"✅ 已上传至 B 站草稿箱\n{result}"
    except Exception as e:
        return f"❌ 上传失败: {e}\n提示: 请在 config.yaml 配置 bilibili.sessdata 和 bili_jct"


def _get_slang_table():
    db = load_slang_db()
    return [[k, v] for k, v in db.items()]


def _add_slang_term(term: str, meaning: str):
    if not term or not meaning:
        return _get_slang_table(), "请填写词汇和释义"
    save_slang_term(term, meaning)
    return _get_slang_table(), f"已添加: {term}"


def _rows_to_lists(rows) -> list[list]:
    """把 Gradio Dataframe 回调值（pandas DataFrame / 数组 / None）统一转成 list[list]。

    gradio 6 的 Dataframe 组件默认 type="pandas"，change / click 等事件的回调
    收到的是 DataFrame，直接 `rows or []` 会对 DataFrame 调用 bool() 抛异常。
    """
    if rows is None:
        return []
    if hasattr(rows, "to_dict"):  # pandas / polars DataFrame
        if hasattr(rows, "to_numpy"):
            arr = rows.to_numpy()
        elif hasattr(rows, "values"):
            arr = rows.values
        else:
            arr = None
        if arr is not None:
            cleaned = []
            for row in arr.tolist():
                cleaned.append([None if (isinstance(c, float) and c != c) else c for c in row])
            return cleaned
    if isinstance(rows, list):
        return rows
    try:
        return [list(r) for r in rows]
    except TypeError:
        return []


def _rows_to_payload(rows: list) -> list[dict]:
    """把 Dataframe 行转成 JSON 安全的字幕数据（时间用秒）。"""
    payload = []
    for r in _rows_to_lists(rows):
        if not r or len(r) < 5:
            continue
        try:
            s = srt_time_to_seconds(str(r[1]))
            e = srt_time_to_seconds(str(r[2]))
        except (ValueError, IndexError):
            continue
        payload.append(
            {
                "s": s,
                "e": e,
                "cn": str(r[3] or ""),
                "en": str(r[4] or ""),
                "note": str(r[5]) if len(r) > 5 else "",
            }
        )
    return payload


def _build_player_html(
    video_path: str | None,
    rows: list,
    template: str = "classic",
    show_subs: bool = True,
    selected: int | None = None,
    font_size: float = 56.0,
) -> str:
    """生成自建播放器的 HTML 载荷（视频路径 + 字幕数据 + 特效模板 + 显示开关 + 时间轴选中行）。"""
    subs = html.escape(
        json.dumps(_rows_to_payload(rows), ensure_ascii=False), quote=True
    )
    vp = html.escape((video_path or "").replace("\\", "/"), quote=True)
    tpl = html.escape(_template_key(template), quote=True)
    sel = -1 if selected is None else int(selected)
    return (
        f'<div id="cb-player-data" data-subs="{subs}" data-video="{vp}" '
        f'data-template="{tpl}" data-show-subs="{str(show_subs).lower()}" '
        f'data-selected="{sel}" data-fontsize="{font_size}"></div>'
    )


_PLAYER_JS = r"""
(() => {
  const root = element;
  const cfg = window.gradio_config || {};
  const fileBase = cfg.root || '';

  function readData() {
    const el = root.querySelector('#cb-player-data');
    if (!el) return { subs: [], video: '', template: 'classic', show_subs: true, selected: -1, font_size: 56 };
    let subs = [];
    try { subs = JSON.parse(el.dataset.subs || '[]'); } catch (e) {}
    return {
      subs,
      video: el.dataset.video || '',
      template: el.dataset.template || 'classic',
      show_subs: el.dataset.showSubs !== 'false',
      selected: parseInt(el.dataset.selected || '-1', 10),
      font_size: parseFloat(el.dataset.fontsize || '56'),
    };
  }
  function fileUrl(p) {
    return fileBase + '/gradio_api/file=' + encodeURIComponent(p);
  }
  function parseSrtTime(ts) {
    const m = String(ts).trim().match(/^(\d+):(\d{2}):(\d{2})[.,]\d{3}$/);
    if (!m) return NaN;
    return (+m[1]) * 3600 + (+m[2]) * 60 + (+m[3]);
  }
  function esc(s) {
    return String(s || '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }
  function fmtSrt(sec) {
    sec = Math.max(0, sec);
    let totalMs = Math.round(sec * 1000);
    const h = Math.floor(totalMs / 3600000); totalMs %= 3600000;
    const m = Math.floor(totalMs / 60000); totalMs %= 60000;
    const s = Math.floor(totalMs / 1000); totalMs %= 1000;
    const two = (n) => String(n).padStart(2, '0');
    const thr = (n) => String(n).padStart(3, '0');
    return two(h) + ':' + two(m) + ':' + two(s) + ',' + thr(totalMs);
  }

  // 播放器只创建一次，挂在 HTML 组件元素之后（避免 value 更新时被重建）
  let wrap = document.getElementById('cb-player-wrap');
  if (!wrap) {
    wrap = document.createElement('div');
    wrap.id = 'cb-player-wrap';
    wrap.style.cssText = 'position:relative;width:100%;max-width:960px;margin:2px auto 4px;background:#000;border-radius:8px;overflow:hidden;';
    const v = document.createElement('video');
    v.id = 'cb-video';
    v.controls = true;
    v.controlsList = 'nofullscreen';
    v.playsInline = true;
    v.preload = 'metadata';
    v.style.cssText = 'width:100%;display:block;';
    const layer = document.createElement('div');
    layer.id = 'cb-sub-layer';
    layer.style.cssText = 'position:absolute;left:6%;right:6%;bottom:7%;text-align:center;pointer-events:none;font-family:-apple-system,Segoe UI,sans-serif;';
    const tl = document.createElement('div');
    tl.id = 'cb-timeline';
    tl.style.cssText = 'position:relative;width:100%;height:48px;background:rgba(255,255,255,0.05);border-top:1px solid rgba(255,255,255,0.14);cursor:default;touch-action:none;user-select:none;';
    const ph = document.createElement('div');
    ph.id = 'cb-playhead';
    ph.style.cssText = 'position:absolute;top:0;bottom:0;width:2px;background:#ff5252;pointer-events:none;display:none;';
    tl.appendChild(ph);
    const mq = document.createElement('div');
    mq.id = 'cb-marquee';
    mq.style.cssText = 'position:absolute;top:0;bottom:0;border:1px dashed #E6A817;background:rgba(230,168,23,0.15);pointer-events:none;display:none;z-index:5;';
    tl.appendChild(mq);
    // 平移滑块（时间轴下方）
    const sb = document.createElement('div');
    sb.id = 'cb-scrollbar';
    sb.style.cssText = 'position:relative;width:100%;height:10px;background:rgba(255,255,255,0.08);touch-action:none;user-select:none;';
    const sbt = document.createElement('div');
    sbt.id = 'cb-scrollbar-thumb';
    sbt.style.cssText = 'position:absolute;top:1px;bottom:1px;background:rgba(255,255,255,0.4);border-radius:4px;cursor:grab;min-width:14px;';
    sb.appendChild(sbt);
    wrap.append(v, layer, tl, sb);
    root.after(wrap);
  }
  const video = wrap.querySelector('#cb-video');
  const layer = wrap.querySelector('#cb-sub-layer');
  const tl = wrap.querySelector('#cb-timeline');
  const ph = wrap.querySelector('#cb-playhead');
  const mq = wrap.querySelector('#cb-marquee');
  const sb = wrap.querySelector('#cb-scrollbar');
  const sbt = wrap.querySelector('#cb-scrollbar-thumb');

  // 全屏：隐藏原生全屏按钮（controlsList=nofullscreen），改用自定按钮对整个 wrap 全屏，
  // 这样字幕层（兄弟 div）会一起进全屏，避免"只有 video 全屏、字幕不跟随 / 闪烁弹回"。
  const fsBtn = document.createElement('div');
  fsBtn.id = 'cb-fs-btn';
  fsBtn.textContent = '⛶';
  fsBtn.title = '全屏';
  fsBtn.style.cssText = 'position:absolute;top:8px;right:8px;z-index:20;width:34px;height:34px;display:flex;align-items:center;justify-content:center;background:rgba(0,0,0,0.55);color:#fff;font-size:16px;border-radius:6px;cursor:pointer;user-select:none;';
  fsBtn.addEventListener('click', function (e) {
    e.stopPropagation();
    if (document.fullscreenElement) {
      if (document.exitFullscreen) document.exitFullscreen();
    } else if (wrap.requestFullscreen) {
      wrap.requestFullscreen();
    }
  });
  wrap.appendChild(fsBtn);

  let subs = [];
  let template = 'classic';
  let show_subs = true;
  let font_size = 56;
  let selected = -1;
  let selectedSet = new Set();   // 选中的行号集合（支持框选多选）
  let duration = 0;

  const TEMPLATE_STYLES = {
    classic: { cn: '#FFD54F', en: '#FFFFFF', note: '#8FD3FF' },
    neon: { cn: '#00E676', en: '#00E5FF', note: '#FF80AB' },
    minimal: { cn: '#FFFFFF', en: '#C0C0C0', note: '#AAAAAA' },
  };

  function renderSubs() {
    if (!show_subs || !subs.length) { layer.innerHTML = ''; return; }
    const t = video.currentTime || 0;
    let cur = null;
    for (let i = 0; i < subs.length; i++) {
      if (t >= subs[i].s && t < subs[i].e) { cur = subs[i]; break; }
    }
    if (!cur) { layer.innerHTML = ''; return; }
    const st = TEMPLATE_STYLES[template] || TEMPLATE_STYLES.classic;
    // 字号按「预览框高度 × font_size/1080」计算，与 ASS 压制（font_size 相对 1080p）比例一致 → 所见即所得
    const boxH = video.clientHeight || 400;
    const cnPx = boxH * font_size / 1080;
    const enPx = cnPx * 0.6;
    const notePx = cnPx * 0.5;
    let h = '<div style="font-size:' + cnPx.toFixed(1) + 'px;font-weight:600;color:' + st.cn + ';text-shadow:0 0 4px #000,0 0 8px #000;">' + esc(cur.cn) + '</div>';
    if (cur.en) h += '<div style="font-size:' + enPx.toFixed(1) + 'px;color:' + st.en + ';text-shadow:0 0 3px #000;">' + esc(cur.en) + '</div>';
    if (cur.note) h += '<div style="font-size:' + notePx.toFixed(1) + 'px;color:' + st.note + ';text-shadow:0 0 3px #000;">' + esc(cur.note) + '</div>';
    layer.innerHTML = h;
  }
  function applyVideo(p) {
    if (!p) return;
    const url = fileUrl(p);
    if (video.src !== url) { video.src = url; video.load(); }
  }

  // ---------- 字幕时间轴（视频正下方）----------
  const MIN_DUR = 0.3;       // 字幕最短时长（秒）
  const MIN_SEG_PX = 1;      // 线段最小可视宽度（像素），保证缩小到全貌时仍能看到
  let zoom = 0;              // 缩放：每秒多少像素；0 = 未初始化（renderTimeline 里按全貌 fit 计算）
  let offset = 0;            // 视窗左边缘对应的时间（秒）

  function fitZoom() {
    const w = tl.clientWidth || 1;
    return w / (duration || 1);
  }
  function clampOffset(v) {
    const fit = fitZoom();
    if (zoom <= fit) return 0;
    const viewSec = (tl.clientWidth || 0) / zoom;
    return Math.max(0, Math.min(duration - viewSec, v));
  }

  function updatePlayhead() {
    if (!duration || !zoom) { ph.style.display = 'none'; return; }
    const t = video.currentTime || 0;
    const leftPx = (t - offset) * zoom;
    if (leftPx < -2 || leftPx > (tl.clientWidth || 0) + 2) { ph.style.display = 'none'; return; }
    ph.style.display = 'block';
    ph.style.left = leftPx + 'px';
  }

  function updateScrollbar() {
    if (!duration || !zoom) { sbt.style.width = '100%'; sbt.style.left = '0px'; return; }
    const fit = fitZoom();
    if (zoom <= fit) { sbt.style.width = '100%'; sbt.style.left = '0px'; return; }
    const viewSec = (tl.clientWidth || 0) / zoom;
    const sbW = sb.clientWidth || 1;
    const thumbW = Math.max(14, (viewSec / duration) * sbW);
    sbt.style.width = thumbW + 'px';
    sbt.style.left = Math.min(sbW - thumbW, Math.max(0, (offset / duration) * sbW)) + 'px';
  }

  function renderTimeline() {
    tl.querySelectorAll('.cb-seg').forEach((el) => el.remove());
    if (!duration || !subs.length) { updatePlayhead(); updateScrollbar(); return; }
    const fit = fitZoom();
    if (!zoom || zoom < fit) { zoom = fit; offset = 0; }
    const viewW = tl.clientWidth || 0;
    for (let i = 0; i < subs.length; i++) {
      const s = subs[i];
      const leftPx = (s.s - offset) * zoom;
      const widthPx = (s.e - s.s) * zoom;
      if (leftPx + widthPx < 0 || leftPx > viewW) continue;   // 视窗外，跳过
      const isSel = selectedSet.has(i);
      const seg = document.createElement('div');
      seg.className = 'cb-seg';
      seg.dataset.i = i;
      seg.style.cssText = 'position:absolute;height:20px;bottom:4px;border-radius:3px;' +
        'background:' + (isSel ? '#E6A817' : 'rgba(230,168,23,0.30)') + ';' +
        'left:' + leftPx + 'px;width:' + Math.max(MIN_SEG_PX, widthPx) + 'px;' +
        'box-shadow:0 0 3px rgba(0,0,0,0.6);cursor:default;z-index:' + (isSel ? 2 : 1) + ';';
      if (widthPx >= 10) {
        const num = document.createElement('span');
        num.textContent = String(i + 1);
        num.style.cssText = 'position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);font-size:10px;color:#111;font-weight:700;pointer-events:none;line-height:1;';
        seg.appendChild(num);
      }
      const mkHandle = (side) => {
        const h = document.createElement('div');
        h.style.cssText = 'position:absolute;top:0;bottom:0;' + side + ':0;width:6px;cursor:ew-resize;';
        h.dataset.mode = side;
        return h;
      };
      seg.appendChild(mkHandle('left'));
      seg.appendChild(mkHandle('right'));
      seg.addEventListener('pointerdown', onSegDown);
      tl.appendChild(seg);
    }
    updatePlayhead();
    updateScrollbar();
  }

  let drag = null;       // 线段拖拽（调长短 / 群体平移）
  let marquee = null;    // 空白框选
  let scrollDrag = null; // 滑块拖动

  function onSegDown(e) {
    e.preventDefault();
    e.stopPropagation();
    const seg = e.currentTarget;
    const i = parseInt(seg.dataset.i, 10);
    const mode = (e.target.dataset && e.target.dataset.mode) || 'move';
    if (mode === 'move') {
      // Ctrl/Cmd+点选 = 跳着多选（toggle）；普通点选 = 单选（已选中则保持多选整体移动）。
      // 只做前端表格跳转高亮，不回传 select（避免 roundtrip 触发表格重渲染冲掉高亮）
      if (e.ctrlKey || e.metaKey) {
        if (selectedSet.has(i)) { selectedSet.delete(i); } else { selectedSet.add(i); }
        selected = i;
        scrollTableToRow(i);
        renderTimeline();
        return;
      }
      if (!selectedSet.has(i)) {
        selectedSet = new Set([i]);
        selected = i;
        scrollTableToRow(i);
      } else {
        selected = i;
        scrollTableToRow(i);
      }
      renderTimeline();
      drag = { mode: 'move', ids: Array.from(selectedSet).sort((a, b) => a - b), startX: e.clientX, orig: {} };
      drag.ids.forEach((id) => { drag.orig[id] = { s: subs[id].s, e: subs[id].e }; });
    } else {
      // 拖两端 handle：调长短，单选该段
      if (!selectedSet.has(i)) {
        selectedSet = new Set([i]);
        selected = i;
        scrollTableToRow(i);
        renderTimeline();
      }
      drag = { mode: mode, i: i, startX: e.clientX, origS: subs[i].s, origE: subs[i].e };
    }
    try { tl.setPointerCapture(e.pointerId); } catch (err) {}
  }

  function onSegMove(e) {
    if (!drag) return;
    if (!duration || !zoom) return;
    const dSec = (e.clientX - drag.startX) / zoom;
    if (drag.mode === 'left') {
      const i = drag.i;
      const prevE = i > 0 ? subs[i - 1].e : 0;
      subs[i].s = Math.min(drag.origE - MIN_DUR, Math.max(prevE, drag.origS + dSec));
    } else if (drag.mode === 'right') {
      const i = drag.i;
      const nextS = i < subs.length - 1 ? subs[i + 1].s : duration;
      subs[i].e = Math.max(drag.origS + MIN_DUR, Math.min(nextS, drag.origE + dSec));
    } else {
      // move：群体平移，整体保持时长，集合两端不越过相邻字幕
      const ids = drag.ids;
      const minIdx = ids[0];
      const maxIdx = ids[ids.length - 1];
      const lo = minIdx > 0 ? subs[minIdx - 1].e - drag.orig[minIdx].s : -Infinity;
      const hi = maxIdx < subs.length - 1 ? subs[maxIdx + 1].s - drag.orig[maxIdx].e : Infinity;
      const shift = Math.min(hi, Math.max(lo, dSec));
      ids.forEach((id) => {
        subs[id].s = drag.orig[id].s + shift;
        subs[id].e = drag.orig[id].e + shift;
      });
    }
    renderTimeline();
  }

  function onSegUp(e) {
    if (!drag) return;
    try { tl.releasePointerCapture(e.pointerId); } catch (err) {}
    drag = null;
    const rows = subs.map((s, i) => [i + 1, fmtSrt(s.s), fmtSrt(s.e)]);
    sendTimeline({ type: 'drag', rows: rows });
  }

  // 空白：按下准备框选；拖动超阈值 = 框选多选，未拖动 = 单击跳转 + 清空选中
  function onBlankDown(e) {
    if (e.target !== tl) return;
    if (!duration || !zoom) return;
    marquee = { startX: e.clientX, moved: false };
    try { tl.setPointerCapture(e.pointerId); } catch (err) {}
  }
  function onBlankMove(e) {
    if (drag) { onSegMove(e); return; }
    if (!marquee) return;
    const dx = e.clientX - marquee.startX;
    if (!marquee.moved && Math.abs(dx) > 4) marquee.moved = true;
    if (marquee.moved) {
      const rect = tl.getBoundingClientRect();
      const x1 = Math.min(marquee.startX, e.clientX) - rect.left;
      const x2 = Math.max(marquee.startX, e.clientX) - rect.left;
      mq.style.display = 'block';
      mq.style.left = x1 + 'px';
      mq.style.width = (x2 - x1) + 'px';
      const t1 = offset + x1 / zoom;
      const t2 = offset + x2 / zoom;
      const newSet = new Set();
      for (let i = 0; i < subs.length; i++) {
        if (subs[i].e > t1 && subs[i].s < t2) newSet.add(i);
      }
      selectedSet = newSet;
      renderTimeline();
    }
  }
  function onBlankUp(e) {
    if (drag) { onSegUp(e); return; }
    if (!marquee) return;
    const wasMoved = marquee.moved;
    marquee = null;
    mq.style.display = 'none';
    try { tl.releasePointerCapture(e.pointerId); } catch (err) {}
    if (!wasMoved) {
      // 单击空白：跳转 + 清空选中
      const rect = tl.getBoundingClientRect();
      const t = offset + (e.clientX - rect.left) / zoom;
      video.currentTime = Math.max(0, Math.min(duration, t));
      updatePlayhead();
      selectedSet = new Set();
      selected = -1;
      renderTimeline();
    } else if (selectedSet.size > 0) {
      // 框选结束：表格跳转到框选的第一条
      const first = Math.min.apply(null, Array.from(selectedSet));
      selected = first;
      scrollTableToRow(first);
    }
  }

  // 删除选中的字幕（框选 / Ctrl 跳选后按 Delete 键）
  function deleteSelected() {
    if (!selectedSet.size) return;
    if (!window.confirm('确认删除选中的 ' + selectedSet.size + ' 条字幕？此操作不可撤销。')) return;
    const indices = Array.from(selectedSet).sort((a, b) => a - b);
    sendTimeline({ type: 'delete', indices: indices });
    indices.slice().sort((a, b) => b - a).forEach((i) => { subs.splice(i, 1); });
    selectedSet = new Set();
    selected = -1;
    renderTimeline();
    renderSubs();
  }
  document.addEventListener('keydown', function (e) {
    if (e.key !== 'Delete') return;
    const t = e.target;
    if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.isContentEditable)) return;
    if (!selectedSet.size) return;
    e.preventDefault();
    deleteSelected();
  });

  tl.addEventListener('pointerdown', onBlankDown);
  tl.addEventListener('pointermove', onBlankMove);
  tl.addEventListener('pointerup', onBlankUp);
  tl.addEventListener('pointercancel', onBlankUp);

  // 滑块：拖动平移视窗
  sbt.addEventListener('pointerdown', function (e) {
    e.preventDefault();
    e.stopPropagation();
    scrollDrag = { startX: e.clientX, startOffset: offset };
    try { sbt.setPointerCapture(e.pointerId); } catch (err) {}
  });
  sbt.addEventListener('pointermove', function (e) {
    if (!scrollDrag) return;
    const sbW = sb.clientWidth || 1;
    const dSec = ((e.clientX - scrollDrag.startX) / sbW) * duration;
    offset = clampOffset(scrollDrag.startOffset + dSec);
    renderTimeline();
  });
  sbt.addEventListener('pointerup', function (e) {
    scrollDrag = null;
    try { sbt.releasePointerCapture(e.pointerId); } catch (err) {}
  });

  // 滚轮缩放：以鼠标位置为锚点，向上放大、向下缩小，缩到最小回到全貌
  tl.addEventListener('wheel', function (e) {
    e.preventDefault();
    if (!duration) return;
    const rect = tl.getBoundingClientRect();
    if (rect.width <= 0) return;
    const fit = fitZoom();
    if (!zoom || zoom < fit) { zoom = fit; offset = 0; }
    const anchorT = offset + (e.clientX - rect.left) / zoom;
    const factor = e.deltaY < 0 ? 1.3 : (1 / 1.3);
    let nz = zoom * factor;
    if (nz < fit) { nz = fit; offset = 0; }
    else {
      nz = Math.min(nz, fit * 400);
      offset = clampOffset(anchorT - (e.clientX - rect.left) / nz);
    }
    zoom = nz;
    renderTimeline();
  }, { passive: false });

  // 双击空白 → 复位全貌
  tl.addEventListener('dblclick', function (e) {
    if (e.target !== tl) return;
    zoom = fitZoom();
    offset = 0;
    renderTimeline();
  });

  // 表格联动：跳转到指定行并高亮（gradio 6 Dataframe 虚拟表格，前端直接操作 DOM）
  let hlTimer = null;
  let hlRow = null;
  let hlLoopTimer = null;   // 重试循环句柄：点新黄条时取消旧循环，避免高亮在两行间来回抽搐
  function highlightRow(row) {
    if (hlTimer) { clearTimeout(hlTimer); hlTimer = null; }
    if (hlRow && hlRow !== row) hlRow.classList.remove('cb-row-highlight');
    hlRow = row;
    if (row) row.classList.add('cb-row-highlight');
    hlTimer = setTimeout(() => {
      if (hlRow) hlRow.classList.remove('cb-row-highlight');
      hlRow = null;
    }, 2000);
  }
  function scrollTableToRow(i) {
    const viewport = document.querySelector('.subtitle-editor .virtual-table-viewport');
    if (!viewport) return;
    const total = subs.length || 1;
    // 行高不均匀（wrap 换行），按行号比例估算 scrollTop 让目标行进入虚拟渲染窗口。
    // 不要用 scrollIntoView（会再次滚动触发重渲染、把目标行元素替换掉）。
    // 连续重试：虚拟滚动重渲染可能延迟（无头环境 rAF 不触发），row 元素会被替换，
    // 每次重试重新定位并高亮，引用去重避免闪烁。
    viewport.scrollTop = (i / total) * (viewport.scrollHeight - viewport.clientHeight);
    if (hlLoopTimer) { clearTimeout(hlLoopTimer); hlLoopTimer = null; }
    const deadline = Date.now() + 2000;
    const tryHighlight = () => {
      const row = viewport.querySelector('.virtual-row[data-index="' + i + '"]');
      highlightRow(row);
      if (Date.now() < deadline) hlLoopTimer = setTimeout(tryHighlight, 120);
      else hlLoopTimer = null;
    };
    hlLoopTimer = setTimeout(tryHighlight, 80);
  }

  // 回传：写入隐藏文本框并触发 gradio change，Python 端更新表格 / 高亮
  function sendTimeline(payload) {
    const rootEl = document.getElementById('cb-timeline-cmd');
    if (!rootEl) return;
    const input = rootEl.querySelector('input, textarea') || rootEl;
    try {
      const proto = input.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
      const desc = Object.getOwnPropertyDescriptor(proto, 'value');
      desc.set.call(input, JSON.stringify(payload));
      input.dispatchEvent(new Event('input', { bubbles: true }));
    } catch (err) {}
  }

  const d0 = readData();
  subs = d0.subs;
  template = d0.template;
  show_subs = d0.show_subs;
  selected = d0.selected;
  font_size = d0.font_size;
  selectedSet = selected >= 0 ? new Set([selected]) : new Set();
  applyVideo(d0.video);
  renderSubs();
  renderTimeline();

  // 双击字幕行 → 视频暂停跳转到该行开始时间（单击只用于选中行编辑，不干扰视频位置）
  // 用 capture 阶段监听，确保在 gradio 表格 cell 层 stopPropagation 之前捕获到双击
  document.addEventListener('dblclick', function (e) {
    try {
      const t = e.target;
      if (!t || !t.closest) return;
      if (!t.closest('.subtitle-editor')) return;
      // gradio 6 的可见数据行是 div.virtual-row > div.body-cell（不再是 tr > td），
      // 但旧版/隐藏测量行仍是 td，两种都兼容
      const cell = t.closest('.body-cell, td');
      if (!cell) return;
      const row = cell.closest('.virtual-row, tr');
      if (!row) return;
      const cells = row.querySelectorAll('td, .body-cell');
      if (cells.length < 3) return;
      const sec = parseSrtTime(cells[1].textContent);
      if (!isNaN(sec)) { video.currentTime = sec; video.pause(); renderSubs(); }
    } catch (err) {}
  }, true);

  // 表格编辑 / 任务切换 / 时间轴回写时，value 变化 → 刷新字幕叠加层 + 时间轴
  if (typeof watch === 'function') {
    watch('value', function () {
      const d = readData();
      const subLenChanged = (subs.length !== d.subs.length);
      subs = d.subs;
      template = d.template;
      show_subs = d.show_subs;
      selected = d.selected;
      font_size = d.font_size;
      if (subLenChanged) {
        selectedSet = new Set();   // 任务切换：清空多选
      } else if (d.selected >= 0) {
        selectedSet = new Set([d.selected]);   // 表格点选 / 后端单选
      }
      applyVideo(d.video);
      renderSubs();
      renderTimeline();
    });
  }

  video.addEventListener('timeupdate', function () { renderSubs(); updatePlayhead(); });
  video.addEventListener('loadedmetadata', function () {
    duration = video.duration || 0;
    renderTimeline();
    renderSubs();
  });
  video.addEventListener('seeked', renderSubs);

  // 兜底：视频若从缓存加载（loadedmetadata 在监听注册前就 fire），补一次渲染，
  // 否则时间轴闭包里的 duration 一直是 0，线段永远不出现
  if (video.readyState >= 1 && video.duration) {
    duration = video.duration;
    renderTimeline();
    renderSubs();
  }

  // 窗口尺寸变化 → 重绘时间轴（fit 缩放随宽度自适应）
  window.addEventListener('resize', function () {
    if (duration) renderTimeline();
  });
})();
"""


# 歌词范围选择器 JS：上方迷你时间轴(黄条) + 下方歌词清单(复选框，联动)
# 拖动两端手柄 → 自动勾选圈住的歌词；点复选框 → 手动勾选/取消；
# 导入只取勾选的行（通过 cb-lyric-sel-cmd 回传 {indices:[...]}）。
_LYRIC_SEL_JS = r"""
(() => {
  const root = element;
  const fmtSrt = (sec) => {
    sec = Math.max(0, sec);
    let totalMs = Math.round(sec * 1000);
    const h = Math.floor(totalMs / 3600000); totalMs %= 3600000;
    const m = Math.floor(totalMs / 60000); totalMs %= 60000;
    const s = Math.floor(totalMs / 1000); totalMs %= 1000;
    const two = (n) => String(n).padStart(2, '0');
    const thr = (n) => String(n).padStart(3, '0');
    return two(h) + ':' + two(m) + ':' + two(s) + ',' + thr(totalMs);
  };

  function getLines(sel) {
    try { return JSON.parse(sel.dataset.lines || '[]'); } catch (e) { return []; }
  }
  function sendCmd(indices) {
    const cmd = document.getElementById('cb-lyric-sel-cmd');
    if (!cmd) return;
    const input = cmd.querySelector('input, textarea') || cmd;
    const proto = input.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    const desc = Object.getOwnPropertyDescriptor(proto, 'value');
    desc.set.call(input, JSON.stringify({ indices: indices }));
    input.dispatchEvent(new Event('input', { bubbles: true }));
  }
  // 回传所有勾选的索引（对应 lines 的下标）
  function syncChecks(sel) {
    const boxes = sel.querySelectorAll('.cb-lyric-chk');
    const idx = [];
    boxes.forEach((cb, i) => { if (cb.checked) idx.push(i); });
    const info = sel.querySelector('.cb-lyric-range-info');
    if (info) info.textContent = '已勾选 ' + idx.length + ' 句（导入时只取勾选的）';
    sendCmd(idx);
  }
  // 根据手柄范围更新勾选（选中范围内的行）
  function updateByRange(sel) {
    const tlEl = sel.querySelector('.cb-lyric-tl');
    const w = tlEl.clientWidth || 1;
    const dur = parseFloat(sel.dataset.dur || '0');
    if (!w || !dur) return;
    const lh = sel.querySelector('.cb-lyric-hdl-l');
    const rh = sel.querySelector('.cb-lyric-hdl-r');
    if (!lh || !rh) return;
    const t1 = (parseFloat(lh.style.left) || 0) / w * dur;
    const t2 = (parseFloat(rh.style.left) || w) / w * dur;
    const lines = getLines(sel);
    const boxes = sel.querySelectorAll('.cb-lyric-chk');
    for (let i = 0; i < lines.length; i++) {
      const s = lines[i].s;
      boxes[i].checked = (s >= t1 - 0.3 && s <= t2 + 0.3);
    }
    syncChecks(sel);
  }

  function render(sel) {
    const tlEl = sel.querySelector('.cb-lyric-tl');
    const listEl = sel.querySelector('.cb-lyric-list');
    if (!tlEl) return;
    const lines = getLines(sel);
    const dur = parseFloat(sel.dataset.dur || '0');
    tlEl.innerHTML = '';
    listEl.innerHTML = '';
    if (!dur || !lines.length) return;
    const w = tlEl.clientWidth || 1;
    const px = (t) => (t / dur) * w;
    const segH = tlEl.clientHeight;
    const esc = (s) => String(s || '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    const segHtml = lines.map((l) => {
      const left = px(l.s);
      const width = Math.max(1.5, px(l.e) - px(l.s));
      return '<div class="cb-lyric-seg" style="position:absolute;top:' + (segH * 0.3) + 'px;height:' + (segH * 0.4) + 'px;left:' + left + 'px;width:' + width + 'px;background:#E6A817;border-radius:2px;"></div>';
    }).join('');
    const handles = '<div class="cb-lyric-hdl cb-lyric-hdl-l" style="position:absolute;top:2px;bottom:2px;left:0;width:10px;background:#ff8a65;border-radius:3px;cursor:ew-resize;z-index:2;"></div>' +
      '<div class="cb-lyric-hdl cb-lyric-hdl-r" style="position:absolute;top:2px;bottom:2px;left:' + w + 'px;width:10px;background:#ff8a65;border-radius:3px;cursor:ew-resize;z-index:2;margin-left:-10px;"></div>';
    tlEl.innerHTML = segHtml + handles;

    // 歌词清单：复选框 + 时间 + 文本
    const rows = lines.map((l, i) =>
      '<label class="cb-lyric-row" style="display:flex;align-items:center;gap:8px;padding:3px 6px;cursor:pointer;font-size:13px;border-bottom:1px solid rgba(0,0,0,0.05);">' +
      '<input type="checkbox" class="cb-lyric-chk" style="flex:0 0 auto;" checked>' +
      '<span style="flex:0 0 92px;color:#888;font-variant-numeric:tabular-nums;">' + fmtSrt(l.s) + '</span>' +
      '<span style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">' + esc(l.t) + '</span>' +
      '</label>'
    ).join('');
    listEl.innerHTML = rows;

    // 复选框手动勾选 → 同步
    listEl.querySelectorAll('.cb-lyric-chk').forEach((cb) => {
      cb.addEventListener('change', () => syncChecks(sel));
    });
    syncChecks(sel);
  }

  function init(sel) {
    render(sel);
    const tlEl = sel.querySelector('.cb-lyric-tl');
    const dur = parseFloat(sel.dataset.dur || '0');
    const w = () => tlEl.clientWidth || 1;
    // 手柄拖拽 → 更新勾选
    sel.addEventListener('pointerdown', function (e) {
      const hdl = e.target.closest('.cb-lyric-hdl');
      if (!hdl) return;
      const which = hdl.classList.contains('cb-lyric-hdl-l') ? 'l' : 'r';
      const startX = e.clientX;
      const startL = parseFloat(hdl.style.left) || 0;
      const move = function (ev) {
        const dx = ev.clientX - startX;
        let nl = Math.max(0, Math.min(w(), startL + dx));
        if (which === 'l' && nl > w() - 14) nl = w() - 14;
        if (which === 'r' && nl < 14) nl = 14;
        hdl.style.left = nl + 'px';
        updateByRange(sel);
      };
      const up = function () {
        window.removeEventListener('pointermove', move);
        window.removeEventListener('pointerup', up);
      };
      window.addEventListener('pointermove', move);
      window.addEventListener('pointerup', up);
    });
    // 双击复位全选（重置手柄 + 全勾）
    sel.addEventListener('dblclick', function (e) {
      if (e.target.closest('.cb-lyric-hdl')) return;
      const lh = sel.querySelector('.cb-lyric-hdl-l');
      const rh = sel.querySelector('.cb-lyric-hdl-r');
      if (lh) lh.style.left = '0px';
      if (rh) rh.style.left = w() + 'px';
      sel.querySelectorAll('.cb-lyric-chk').forEach((cb) => { cb.checked = true; });
      syncChecks(sel);
    });
  }

  const selEl = root.querySelector('#cb-lyric-sel') || root;
  init(selEl);
  // 值变化（候选切换）→ 重新渲染
  if (typeof watch === 'function') {
    watch('value', function () { render(selEl); });
  }
})();
"""


_TASK_LIST_JS = r"""
(() => {
  // 任务列表按钮：事件委托，点击「停止/删除/删除叉」→ 写隐藏 task_cmd 通道回传 Python
  element.addEventListener('click', function (e) {
    const btn = e.target.closest('[data-action]');
    if (!btn) return;
    e.preventDefault();
    if (btn.dataset.action === 'delete' && !window.confirm('确认删除该任务？此操作不可恢复。')) return;
    const payload = {
      action: btn.dataset.action,
      key: btn.dataset.key || '',
      work_dir: btn.dataset.workDir || '',
    };
    const cmdEl = document.getElementById('cb-task-cmd');
    if (!cmdEl) return;
    const input = cmdEl.querySelector('input, textarea') || cmdEl;
    const proto = input.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    const desc = Object.getOwnPropertyDescriptor(proto, 'value');
    desc.set.call(input, JSON.stringify(payload));
    input.dispatchEvent(new Event('input', { bubbles: true }));
  });
})();
"""


def create_app() -> gr.Blocks:
    template_choices = TEMPLATE_CHOICES

    with gr.Blocks(title="CB-BiliAgent V2.0") as app:
        gr.Markdown(
            "# CB-BiliAgent V2.0\n"
            "### Chris Brown 垂类 B 站二创 AI 工作台",
            elem_classes=["main-title"],
        )

        # 摘要区：始终显示当前任务 + 进行中进度（折叠收起时也可见）
        task_summary_html = gr.HTML(
            value=_render_summary(""),
            elem_id="cb-task-summary",
        )
        # 折叠式任务列表（Accordion 默认收起，点开才展开；外观与 gradio 原生组件统一）
        with gr.Accordion("任务列表", open=False):
            task_list_html = gr.HTML(
                value=_render_task_list(),
                elem_id="cb-task-list",
                js_on_load=_TASK_LIST_JS,
            )
        # 任务列表按钮命令通道（隐藏，JS 写 JSON 触发 change 回传 Python）
        task_cmd = gr.Textbox(
            visible=True,
            container=False,
            show_label=False,
            scale=0,
            min_width=0,
            elem_id="cb-task-cmd",
        )
        # 当前选中任务的 work_dir（隐藏通道）：点列表项标题 → 选中 → 触发审校台加载
        current_work_dir = gr.Textbox(
            visible=True,
            container=False,
            show_label=False,
            scale=0,
            min_width=0,
            elem_id="cb-current-workdir",
        )
        timer = gr.Timer(1.0)
        current_video = gr.State("")
        selected_row = gr.State(None)
        _time_slot = gr.Number(0.0, visible=False)
        # 时间轴命令通道：必须保持挂载（visible=False 在 gradio 6 不会渲染进 DOM），
        # 用 CSS 移出屏幕不可见，JS 写入 JSON 触发 change 回传 Python
        timeline_cmd = gr.Textbox(
            visible=True,
            container=False,
            show_label=False,
            scale=0,
            min_width=0,
            elem_id="cb-timeline-cmd",
        )

        with gr.Tabs():
            # ── Tab 1: 新建任务 ──
            with gr.Tab("📥 新建任务"):
                with gr.Row():
                    with gr.Column(scale=2):
                        url_input = gr.Textbox(
                            label="视频链接 (YouTube / IG)",
                            placeholder="https://www.youtube.com/watch?v=...",
                        )
                        local_upload = gr.File(
                            label="或上传本地视频",
                            file_types=["video"],
                        )
                    with gr.Column(scale=1):
                        demucs_check = gr.Checkbox(
                            label="启用人声分离 (Demucs)",
                            value=False,
                            info="适合演唱会/现场，需安装 torch + demucs",
                        )
                        quality_select = gr.Dropdown(
                            label="画质",
                            choices=["最高画质", "2160p (4K)", "1440p (2K)", "1080p", "720p", "480p"],
                            value="最高画质",
                        )
                        with gr.Row():
                            sections_start = gr.Textbox(
                                label="片段开始 (可选)",
                                placeholder="2:53 或 173",
                            )
                            sections_end = gr.Textbox(
                                label="片段结束 (可选)",
                                placeholder="4:20 或 260",
                            )
                        template_select = gr.Dropdown(
                            label="字幕样式模板",
                            choices=template_choices,
                            value=template_choices[0],
                        )
                        probe_btn = gr.Button("🔍 解析视频", size="sm")
                        probe_info = gr.HTML(
                            value="<div style='color:#888;'>点「🔍 解析视频」后，标题/时长/清晰度会显示在这里</div>",
                        )
                start_btn = gr.Button("🚀 开始处理", variant="primary", size="lg")
                process_log = gr.Textbox(
                    label="处理日志",
                    lines=12,
                    interactive=False,
                )

            # ── Tab 2: 审校工作台 ──
            with gr.Tab("✏️ 审校工作台"):
                with gr.Row():
                    review_template = gr.Dropdown(
                        label="字幕特效",
                        choices=template_choices,
                        value=template_choices[0],
                        scale=1,
                    )
                    show_subs = gr.Checkbox(label="显示字幕", value=True, scale=0)
                    subtitle_size = gr.Slider(label="字幕大小", minimum=24, maximum=96, step=2, value=56, scale=1)
                with gr.Row():
                    with gr.Column(scale=3):
                        video_player = gr.HTML(
                            value=_build_player_html(None, []),
                            js_on_load=_PLAYER_JS,
                            elem_classes=["cb-player"],
                        )
                        gr.Markdown("💡 时间轴空白拖动=框选多选、Ctrl+点选=跳选、按 Delete=删除选中；拖两端调长短、拖中间整体移动；双击单元格编辑")
                        gr.Markdown("🛠️ 现场/演唱会识别不准？手动搜这首歌的正确歌词导入：")
                        with gr.Row():
                            lyric_artist = gr.Textbox(label="歌手 (可选)", placeholder="Chris Brown", scale=1)
                            lyric_track = gr.Textbox(label="歌名", placeholder="Party", scale=2)
                            lyric_search_btn = gr.Button("🔍 搜索歌词", scale=0)
                        lyric_candidate = gr.Dropdown(label="歌词候选（搜到后选一个）", interactive=True)
                        lyric_sel = gr.HTML(
                            value=_build_lyric_selector([], 0),
                            js_on_load=_LYRIC_SEL_JS,
                            elem_classes=["cb-lyric-sel"],
                        )
                        with gr.Row():
                            lyric_start = gr.Textbox(label="起点时间 (可选)", placeholder="如 3:20 或 200", scale=1)
                            lyric_import_btn = gr.Button("📥 导入选中歌词到字幕编辑器", variant="secondary", scale=2)
                        lyric_status = gr.Textbox(label="操作状态", interactive=False)
                        lyric_sel_cmd = gr.Textbox(
                            visible=True,
                            container=False,
                            show_label=False,
                            scale=0,
                            min_width=0,
                            elem_id="cb-lyric-sel-cmd",
                        )
                    with gr.Column(scale=2):
                        task_info = gr.Textbox(label="任务信息", interactive=False)
                        subtitle_table = gr.Dataframe(
                            headers=SUBTITLE_HEADERS,
                            label="字幕编辑器 (双击单元格修改)",
                            interactive=True,
                            wrap=True,
                            elem_classes=["subtitle-editor"],
                        )
                        with gr.Row():
                            set_start_btn = gr.Button("⏱ 设为开始", size="sm")
                            set_end_btn = gr.Button("⏱ 设为结束", size="sm")
                            insert_sub_btn = gr.Button("➕ 插入字幕", size="sm")
                            renumber_btn = gr.Button("🔢 重排编号", size="sm")
                        with gr.Row():
                            save_subs_btn = gr.Button("💾 保存字幕修改", variant="primary")
                            redetect_btn = gr.Button("🔁 重新检测字幕", variant="secondary")
                            save_status = gr.Textbox(label="操作状态", interactive=False, scale=2)

            # ── Tab 3: 导出发布 ──
            with gr.Tab("📤 导出发布"):
                with gr.Row():
                    with gr.Column():
                        export_template = gr.Dropdown(
                            label="压制字幕样式",
                            choices=template_choices,
                            value=template_choices[0],
                        )
                        render_btn = gr.Button("🎬 确认并压制导出", variant="primary", size="lg")
                        render_status = gr.Textbox(label="压制状态", interactive=False)
                        output_video = gr.Video(label="成品预览", height=300)
                    with gr.Column():
                        meta_title = gr.Textbox(label="B 站标题")
                        meta_desc = gr.Textbox(label="简介", lines=6)
                        meta_tags = gr.Textbox(label="标签 (逗号分隔)")
                        meta_comment = gr.Textbox(label="置顶评论", lines=3)
                        upload_btn = gr.Button("📺 上传 B 站草稿箱", variant="secondary")
                        upload_status = gr.Textbox(label="上传状态", interactive=False, lines=4)

            # ── Tab 4: 俚语词典 ──
            with gr.Tab("📖 俚语词典"):
                gr.Markdown("管理 AAVE / Chris Brown 专属俚语库，自动注入翻译 Prompt")
                slang_table = gr.Dataframe(
                    headers=["词汇", "释义"],
                    value=_get_slang_table(),
                    interactive=False,
                )
                with gr.Row():
                    new_term = gr.Textbox(label="新词汇", scale=1)
                    new_meaning = gr.Textbox(label="释义", scale=2)
                    add_slang_btn = gr.Button("添加", scale=0)
                slang_status = gr.Textbox(label="", interactive=False)

        # ── Event handlers ──
        timer.tick(
            fn=_poll_tasks,
            inputs=current_work_dir,
            outputs=[task_summary_html, task_list_html, probe_info],
        )

        task_cmd.change(
            fn=_task_cmd,
            inputs=[task_cmd, current_work_dir],
            outputs=[task_list_html, task_summary_html, current_work_dir],
        )

        current_work_dir.change(
            fn=_load_task_for_review,
            inputs=current_work_dir,
            outputs=[
                video_player,
                subtitle_table,
                task_info,
                meta_title,
                meta_desc,
                meta_tags,
                meta_comment,
                current_video,
                review_template,
                selected_row,
                subtitle_size,
            ],
        )

        probe_btn.click(
            fn=_probe_video,
            inputs=[url_input],
            outputs=[probe_info],
            api_name="_probe_video",
        )

        start_btn.click(
            fn=_run_new_task,
            inputs=[url_input, local_upload, demucs_check, template_select, sections_start, sections_end, quality_select],
            outputs=[process_log, task_summary_html, task_list_html],
        )

        subtitle_table.change(
            fn=_on_table_change,
            inputs=[subtitle_table, current_video, review_template, show_subs, selected_row, current_work_dir, subtitle_size],
            outputs=video_player,
        )

        subtitle_table.select(
            fn=_record_row,
            inputs=[current_video, subtitle_table, review_template, show_subs, subtitle_size],
            outputs=[selected_row, video_player],
        )

        set_start_btn.click(
            fn=lambda ct, row, table: _set_time_col(ct, row, table, 1),
            inputs=[_time_slot, selected_row, subtitle_table],
            outputs=[subtitle_table, selected_row],
            js="""(ct, row, table) => {
                const v = document.getElementById('cb-video');
                return [v ? v.currentTime : ct, row, table];
            }""",
        )
        set_end_btn.click(
            fn=lambda ct, row, table: _set_time_col(ct, row, table, 2),
            inputs=[_time_slot, selected_row, subtitle_table],
            outputs=[subtitle_table, selected_row],
            js="""(ct, row, table) => {
                const v = document.getElementById('cb-video');
                return [v ? v.currentTime : ct, row, table];
            }""",
        )
        insert_sub_btn.click(
            fn=lambda ct, row, table: _insert_subtitle(ct, row, table),
            inputs=[_time_slot, selected_row, subtitle_table],
            outputs=[subtitle_table, selected_row],
            js="""(ct, row, table) => {
                const v = document.getElementById('cb-video');
                return [v ? v.currentTime : ct, row, table];
            }""",
        )
        renumber_btn.click(
            fn=_renumber,
            inputs=[subtitle_table],
            outputs=[subtitle_table],
        )

        review_template.change(
            fn=_apply_review_style,
            inputs=[review_template, show_subs, current_video, subtitle_table, current_work_dir, selected_row, subtitle_size],
            outputs=video_player,
        )
        show_subs.change(
            fn=_apply_review_style,
            inputs=[review_template, show_subs, current_video, subtitle_table, current_work_dir, selected_row, subtitle_size],
            outputs=video_player,
        )

        subtitle_size.change(
            fn=_set_font_size,
            inputs=[current_work_dir, subtitle_size, current_video, subtitle_table, review_template, show_subs, selected_row],
            outputs=video_player,
        )

        # 时间轴事件（选中高亮 / 拖动回写表格）：用独立隐藏组件做事件源，
        # 避免 Dataframe 自身 change→change 死循环（同组件既输入又输出）
        timeline_cmd.change(
            fn=_timeline_cmd,
            inputs=[current_work_dir, timeline_cmd, subtitle_table, current_video, review_template, show_subs, selected_row, subtitle_size],
            outputs=[subtitle_table, selected_row, video_player],
        )

        save_subs_btn.click(
            fn=_save_subtitle_edits,
            inputs=[current_work_dir, subtitle_table],
            outputs=save_status,
        )

        lyric_search_btn.click(
            fn=_search_lyrics,
            inputs=[lyric_artist, lyric_track],
            outputs=[lyric_candidate, lyric_status],
        )
        lyric_candidate.change(
            fn=_preview_lyric,
            inputs=lyric_candidate,
            outputs=[lyric_sel, lyric_status],
        )
        lyric_import_btn.click(
            fn=_import_lyric,
            inputs=[current_work_dir, lyric_candidate, lyric_start, lyric_sel_cmd],
            outputs=[subtitle_table, video_player, lyric_status],
        )
        redetect_btn.click(
            fn=_redetect_subtitles,
            inputs=[current_work_dir],
            outputs=[subtitle_table, video_player, save_status],
        )

        render_btn.click(
            fn=_render_and_export,
            inputs=[current_work_dir, export_template, subtitle_table],
            outputs=[
                render_status,
                output_video,
                meta_title,
                meta_desc,
                meta_tags,
                meta_comment,
            ],
        )

        upload_btn.click(
            fn=_upload_bilibili,
            inputs=[current_work_dir, meta_title, meta_desc, meta_tags, output_video],
            outputs=upload_status,
        )

        add_slang_btn.click(
            fn=_add_slang_term,
            inputs=[new_term, new_meaning],
            outputs=[slang_table, slang_status],
        )

        # Load first task on startup
        app.load(
            fn=_load_first_task,
            outputs=[
                current_work_dir,
                video_player,
                subtitle_table,
                task_info,
                meta_title,
                meta_desc,
                meta_tags,
                meta_comment,
                current_video,
                review_template,
                selected_row,
                subtitle_size,
            ],
        )

    return app


_APP_CSS = """
.subtitle-editor { min-height: 400px; }
#cb-player-wrap:fullscreen { max-width:none; width:100%; height:100%; display:flex; flex-direction:column; justify-content:center; background:#000; border-radius:0; }
#cb-player-wrap:fullscreen #cb-timeline, #cb-player-wrap:fullscreen #cb-scrollbar { display:none; }
.main-title { text-align: center; margin-bottom: 0; }
/* 时间轴点选 → 表格行跳转高亮 */
.cb-row-highlight {
  background: #b9ac8a !important;
  outline: 2px solid #a37c18 !important;
  outline-offset: -2px;
}
/* 时间轴命令通道：保留在 DOM 但不显示 */
#cb-timeline-cmd {
  position: fixed !important;
  left: -9999px !important;
  top: 0;
  width: 1px;
  height: 1px;
  opacity: 0;
  pointer-events: none;
  border: none;
  padding: 0;
  overflow: hidden;
}
/* 歌词范围选择器命令通道：同 cb-timeline-cmd，保留在 DOM 但不显示 */
#cb-lyric-sel-cmd {
  position: fixed !important;
  left: -9999px !important;
  top: 0;
  width: 1px;
  height: 1px;
  opacity: 0;
  pointer-events: none;
  border: none;
  padding: 0;
  overflow: hidden;
}
/* 任务列表（进度 + 暂停/删除内嵌） */
.cb-task-list {
  border: 1px solid rgba(0,0,0,0.12);
  border-radius: 8px;
  padding: 6px;
  margin: 4px 0;
  max-height: 260px;
  overflow-y: auto;
}
.cb-task {
  padding: 8px 10px;
  border-radius: 6px;
  margin: 3px 0;
}
.cb-task-running { background: rgba(230,168,23,0.10); }
.cb-task-done { display: flex; justify-content: space-between; align-items: center; background: rgba(0,0,0,0.03); }
.cb-task-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.cb-task-title { font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.cb-task-status { color: #b8860b; font-size: 0.85em; white-space: nowrap; }
.cb-task-log { color: #888; font-size: 0.8em; margin: 4px 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.cb-task-actions { display: flex; gap: 8px; }
.cb-task-actions button, .cb-task-done button {
  border: 1px solid rgba(0,0,0,0.15);
  background: #fff;
  color: #1a1a1a;
  border-radius: 4px;
  padding: 3px 10px;
  cursor: pointer;
  font-size: 0.85em;
  white-space: nowrap;
}
.cb-task-actions button { min-width: 64px; text-align: center; }
.cb-task-actions button:hover { background: #f5f5f5; }
.cb-task-done button { color: #c00; padding: 2px 8px; }
.cb-task-done button:hover { background: #fdf0f0; }
.cb-task-empty { color: #999; padding: 10px; text-align: center; }
/* 任务列表命令通道：保留在 DOM 但不显示 */
#cb-task-cmd {
  position: fixed !important;
  left: -9999px !important;
  top: 0;
  width: 1px;
  height: 1px;
  opacity: 0;
  pointer-events: none;
  border: none;
  padding: 0;
  overflow: hidden;
}
/* 当前选中 work_dir 通道：保留在 DOM 但不显示（否则会显示成一个文件路径框） */
#cb-current-workdir {
  position: fixed !important;
  left: -9999px !important;
  top: 0;
  width: 1px;
  height: 1px;
  opacity: 0;
  pointer-events: none;
  border: none;
  padding: 0;
  overflow: hidden;
}
/* 任务列表摘要区（收起折叠栏时也显示当前任务 + 进度） */
.cb-task-summary {
  padding: 8px 10px;
  border: 1px solid rgba(0,0,0,0.12);
  border-radius: 8px;
  margin: 4px 0;
  font-size: 0.95em;
}
.cb-task-progress { color: #b8860b; margin-left: 8px; font-size: 0.9em; }
.cb-task-done.cb-task-current { background: rgba(230,168,23,0.18); outline: 1px solid rgba(184,134,11,0.5); }
"""


def launch(host: str = "127.0.0.1", port: int = 7860, share: bool = False):
    app = create_app()
    out_dir = Path(_get_output_dir()).resolve()
    app.launch(
        server_name=host,
        server_port=port,
        share=share,
        inbrowser=True,
        theme=gr.themes.Soft(primary_hue="amber"),
        css=_APP_CSS,
        allowed_paths=[str(out_dir)],
    )


if __name__ == "__main__":
    launch()

