# CB-BiliAgent

**音乐视频双语字幕与审校工作台**　/　Python · Gradio · faster-whisper · FFmpeg

现场演唱可能延长一句、跳过一段，甚至临时改词。这个工具把歌词文本、识别时间戳和人工校对放在一起，让创作者在压制前就能发现字幕偏差。

[创建任务](docs/cb-newtask.png) · [逐句审校](docs/cb-review.png) · [导出发布](docs/cb-export.png) · [字幕样例](docs/example.ass)

[▶ 观看操作录屏 · 双语字幕审校与本地压制 · 16 秒](https://808bz.github.io/portfolio/demo-z/cb.mp4)

![双语字幕审校界面](docs/cb-review.png)

## 一次制作如何完成

| 阶段 | 工具负责 | 创作者决定 |
| --- | --- | --- |
| 准备 | 处理素材、识别英文、检索歌词 | 选择版本与需要的片段 |
| 对齐 | 结合歌词和转写时间戳匹配演唱位置 | 修正现场即兴段落与译文 |
| 导出 | 生成字幕、压制视频、准备标题文案 | 检查可读性与授权范围，确认后发布 |

## 先试离线演示

只需 Python 3.12。克隆后在 PowerShell 中运行，不需要安装模型或提供密钥。

~~~powershell
git clone https://github.com/808bz/cb-bili-agent.git
cd cb-bili-agent
$env:PYTHONPATH = "src"
python demo.py
~~~

脚本将两条原创双语字幕转换为 output/demo.ass，验证解析和样式导出。它不会下载视频、调用模型或投稿。

## 安装完整工作台

安装 Python 3.12、FFmpeg（含 ffprobe 和字幕滤镜），使用在线来源时按需安装 Node.js。确保这些命令在 PATH 中可用。在仓库根目录执行一次：

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
Copy-Item config/config.example.yaml config/config.yaml
~~~

在本地 config/config.yaml 设置 llm.api_key，也可使用环境变量 CB_LLM_API_KEY。默认服务为 DeepSeek，初次尝试可把 transcription.model_size 改成 tiny，CPU 环境可设 device 为 cpu、compute_type 为 int8。

~~~powershell
.\.venv\Scripts\cb-bili-agent.exe webui
~~~

打开 http://127.0.0.1:7860 ，用一小段有权处理的素材创建任务，转写后逐句检查时间轴，再导出。第一次使用可能需要下载模型。输出默认位于 output/。

录屏从已准备好双语字幕的本地示例任务开始，展示保存与压制。已有字幕时可不配置模型密钥完成压制，此时沿用已有文案。自动翻译和生成发布文案仍需要模型服务。

## 适用范围

主要针对英文音乐视频。嘈杂现场与多人合唱需要人工复核。转写可在本地进行，在线歌词查询、翻译、文案及投稿会分别访问外部服务，可能产生费用。不要把工作台暴露到公网，不要提交个人配置、登录信息或未授权素材。

- 找不到媒体工具时，检查 ffmpeg -version 和 ffprobe -version。
- 下载或歌词查询不可用时，先检查来源权限与网络。第三方平台变动会影响可用性。
- 核心流程在 src/cb_bili_agent/pipeline_v2.py，字幕输出在 modules/ass.py。
