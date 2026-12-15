from pathlib import Path
from cb_bili_agent.utils.srt import parse_srt
from cb_bili_agent.modules.ass import write_ass

entries = parse_srt("""1
00:00:00,000 --> 00:00:02,000
日出时分，街道安静。
A quiet street at sunrise.

2
00:00:02,000 --> 00:00:05,000
第一班车驶过街角。
The first bus turns the corner.
""")
out = Path("output/demo.ass")
out.parent.mkdir(exist_ok=True)
write_ass(out, entries)
assert len(entries) == 2 and "日出" in out.read_text(encoding="utf-8-sig")
print(f"{len(entries)} bilingual cues -> {out}")

