"""LLM-based bilingual subtitle translation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from openai import OpenAI

from cb_bili_agent.utils.cancel import PipelineCancelled
from cb_bili_agent.utils.config import project_root
from cb_bili_agent.utils.slang_rag import format_slang_for_prompt, retrieve_relevant_slang
from cb_bili_agent.utils.srt import (
    SubtitleEntry,
    chunk_entries,
    entries_to_plain_text,
    parse_srt,
    write_srt,
)


def _load_prompt(name: str) -> str:
    path = project_root() / "prompts" / name
    return path.read_text(encoding="utf-8")


# 翻译档位 → 额外风格 prompt 文件；未命中时用基础 translation.txt（默认推荐过审档）
_TONE_PROMPT_FILES = {
    "faithful": "translation_tone_faithful.txt",
    "artistic": "translation_tone_artistic.txt",
}


def _prompt_for_tone(config: dict[str, Any]) -> str:
    """根据 config.translation.tone 选择翻译 prompt。

    review_safe（默认，无专属文件）：用基础 translation.txt（已含信达雅 + B站审核安全化规则）。
    faithful / artistic：加载各自专属风格小文件 + 基础 prompt（扩展点预留）。
    """
    tone = config.get("translation", {}).get("tone", "review_safe")
    base = _load_prompt("translation.txt")
    extra_name = _TONE_PROMPT_FILES.get(tone)
    if extra_name:
        extra_path = project_root() / "prompts" / extra_name
        if extra_path.exists():
            extra = extra_path.read_text(encoding="utf-8")
            return f"{base}\n\n{extra}"
    return base


def _get_client(config: dict[str, Any]) -> OpenAI:
    llm_cfg = config.get("llm", {})
    api_key = llm_cfg.get("api_key", "")
    if not api_key or api_key == "YOUR_API_KEY_HERE":
        raise ValueError(
            "LLM API key not configured. Set config/config.yaml or CB_LLM_API_KEY env var."
        )
    return OpenAI(
        api_key=api_key,
        base_url=llm_cfg.get("base_url"),
    )


def translate_subtitles(
    entries: list[SubtitleEntry],
    output_srt: Path,
    config: dict[str, Any],
    cancel_event=None,
) -> list[SubtitleEntry]:
    """Translate English subtitles to bilingual Chinese/English SRT via LLM."""
    client = _get_client(config)
    llm_cfg = config.get("llm", {})
    model = llm_cfg.get("model", "deepseek-chat")
    temperature = llm_cfg.get("temperature", 0.3)
    chunk_size = config.get("pipeline", {}).get("translation_chunk_size", 30)

    prompt_template = _prompt_for_tone(config)
    full_text = " ".join(e.text for e in entries)
    slang_dict = retrieve_relevant_slang(full_text) if config.get("pipeline", {}).get("use_slang_rag", True) else format_slang_for_prompt()

    all_translated: list[SubtitleEntry] = []
    chunks = chunk_entries(entries, chunk_size)

    for chunk_idx, chunk in enumerate(chunks):
        if cancel_event is not None and cancel_event.is_set():
            raise PipelineCancelled()
        chunk_text = entries_to_plain_text(chunk)
        chunk_slang = retrieve_relevant_slang(chunk_text)
        prompt = prompt_template.format(
            slang_dict=chunk_slang or slang_dict,
            subtitles_chunk=chunk_text,
        )

        response = client.chat.completions.create(
            model=model,
            temperature=temperature,
            messages=[
                {
                    "role": "system",
                    "content": "You are a professional hip-hop/R&B subtitle translator. Output only valid SRT.",
                },
                {"role": "user", "content": prompt},
            ],
        )

        if not response.choices:
            # 空 choices 很罕见但确实会出现（内容被过滤 / 接口异常返回 200），
            # 直接 choices[0] 会抛裸 IndexError，看不出是 LLM 的问题
            raise RuntimeError(
                "LLM 返回了空的 choices（通常是内容被过滤或接口异常）。"
                f"响应摘要：{str(response)[:300]}"
            )
        content = response.choices[0].message.content or ""
        # Strip markdown fences if present
        content = content.strip()
        if content.startswith("```"):
            lines = content.splitlines()
            content = "\n".join(lines[1:-1] if lines[-1].startswith("```") else lines[1:])

        parsed = parse_srt(content)
        if not parsed:
            raise RuntimeError(
                f"LLM returned invalid SRT for chunk {chunk_idx + 1}. "
                f"Response preview: {content[:500]}"
            )
        # 用本地算好的时间戳（输入 chunk 的 start/end），只取 LLM 翻译的文本。
        # LLM 输出 SRT 常把多条压到同一时刻（start==end → 零时长字幕，视频上不显示），
        # 时间戳绝不能信 LLM，只信本地对齐结果；文本按 index 对回输入。
        parsed_by_index = {b.index: b for b in parsed}
        for orig in chunk:
            pb = parsed_by_index.get(orig.index)
            all_translated.append(
                SubtitleEntry(
                    index=orig.index,
                    start=orig.start,
                    end=orig.end,
                    text=pb.text if pb is not None else orig.text,
                )
            )

    # Re-index sequentially
    for i, entry in enumerate(all_translated, start=1):
        entry.index = i

    write_srt(output_srt, all_translated)
    return all_translated
