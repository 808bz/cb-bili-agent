"""Bilibili video upload via bilibili-api-python."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def upload_to_bilibili(
    video_path: Path,
    title: str,
    description: str,
    tags: list[str],
    config: dict[str, Any],
    *,
    tid: int = 130,
    copyright_: int = 1,
) -> dict[str, Any]:
    """Upload video to Bilibili draft box.

    Requires bilibili credentials in config.bilibili section.
    tid=130 is 音乐->欧美音乐分区.
    copyright_: 1=自制, 2=转载
    """
    from bilibili_api import Credential, video_uploader

    bili_cfg = config.get("bilibili", {})
    sessdata = bili_cfg.get("sessdata", "")
    bili_jct = bili_cfg.get("bili_jct", "")
    buvid3 = bili_cfg.get("buvid3", "")

    if not sessdata or not bili_jct:
        raise ValueError(
            "Bilibili credentials not configured. Set sessdata and bili_jct in config.yaml"
        )

    credential = Credential(sessdata=sessdata, bili_jct=bili_jct, buvid3=buvid3 or None)

    meta = video_uploader.VideoMeta(
        tid=tid,
        title=title[:80],
        desc=description[:2000],
        tag=",".join(tags[:12]),
        copyright=copyright_,
        source="" if copyright_ == 1 else bili_cfg.get("source_url", ""),
    )

    uploader = video_uploader.VideoUploader(
        [str(video_path.resolve())],
        meta,
        credential,
    )

    result = uploader.start()
    return {"status": "success", "result": str(result)}
