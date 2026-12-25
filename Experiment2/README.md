# 本地 AI 智能文献与图像管理助手 (Local Multimodal AI Agent)

基于 Python 的本地多模态 AI 助手：用语义理解代替文件名搜索，对本地 **PDF 文献** 做**语义检索 + 自动分类整理**，对本地 **图片** 做**以文搜图**。

---

## 1. 项目简介

- **文献管理**
  - 语义搜索：用自然语言提问（例如“Transformer 的核心架构是什么？”），返回最相关的论文；加 `--pages` 可返回具体页码与片段。
  - 单文件处理：`add_paper` 按给定主题自动判断该论文归属，并移动到对应子文件夹。
  - 批量整理：`organize_papers` 一键扫描目录下所有 PDF，识别主题并归档到 `Topic/` 子目录。
  - 文件索引：`search_paper` 默认返回文件列表；`--pages` 返回页码级片段。
- **图像管理**
  - 以文搜图：`search_image` 用自然语言描述（例如“海边的日落”）匹配本地图片库中最相似的图片。

## 2. 环境配置与依赖安装

- 操作系统：Windows / macOS / Linux
- Python 3.10+（开发于 3.11）
- 内存建议 8 GB+；有 NVIDIA GPU 会自动使用 CUDA
- 依赖清单见 `requirements.txt`：

```bash
python -m pip install -r requirements.txt
```

首次运行会自动下载模型权重（需要联网）：
- `sentence-transformers/all-MiniLM-L6-v2`（文本嵌入，约 90 MB）
- OpenCLIP `ViT-B-32`（`openai` 预训练权重，约 600 MB）

### 测试数据准备（可选）

仓库附带下载脚本，按作业附录拉取 50 篇论文和 COCO128 的 128 张图：

```bash
python scripts/prepare_data.py --all
```

数据位置：`data/papers_raw/*.pdf`、`data/images/*.jpg`。

> 网络提示：本仓库 `config.py` 默认把 `HF_ENDPOINT` 设为 `https://hf-mirror.com`
> （HuggingFace 镜像；可用环境变量覆盖）。`scripts/prepare_data.py` 在 GitHub 直连失败时会自动
> 回退到 `ghproxy.net` / `gh-proxy.com` 镜像下载 COCO128。

## 3. 使用说明

统一入口为根目录下的 `main.py`，所有功能通过子命令调用：

### 3.1 导入论文库

```bash
python main.py index_papers data/papers_raw
```

会提取每篇 PDF 的正文、按页分块（500 字符、80 字符重叠），用 `all-MiniLM-L6-v2` 生成向量并写入 ChromaDB（`.chroma/`）。已索引的文件会自动跳过；加 `--rebuild` 可清空重建。

### 3.2 搜索论文

```bash
# 返回最相关的论文文件（默认 top 5）
python main.py search_paper "Transformer 的核心架构是什么？"

# 返回页码级片段
python main.py search_paper "diffusion model 去噪过程" --pages

# 指定返回条数
python main.py search_paper "reinforcement learning policy optimization" --top_k 3
```

输出示例：

```
 1. [0.412] Attention Is All You Need  p.1
     file: D:\My\Experiment2\data\papers_raw\11_Attention_Is_All_You_Need.pdf
     The dominant sequence transduction models are based on complex recurrent or
     convolutional neural networks ...
     ########
```

### 3.3 添加/分类单篇论文

```bash
python main.py add_paper data/papers_raw/11_Attention_Is_All_You_Need.pdf --topics "CV,NLP,RL"
```

按主题语义匹配后，把论文移动到 `<原目录>/<命中主题>/` 下，并同时建立索引。不想移动文件可加 `--no-move`。

### 3.4 批量整理论文

```bash
python main.py organize_papers data/papers_raw --topics "CV,NLP,RL,Generative,Embodied"
```

扫描 `dir` 下所有 PDF（跳过已在主题子目录里的文件），按内容归类并移入对应子目录，随后批量索引。

### 3.5 导入图片库

```bash
python main.py index_images data/images
```

### 3.6 以文搜图

```bash
python main.py search_image "a dog running on the beach"
python main.py search_image "two people sitting at a dining table" --top_k 3
```

输出示例：

```
 1. [0.301] 000000000081.jpg
     file: D:\My\Experiment2\data\images\000000000081.jpg
     ######
```

## 4. 技术选型

| 模块 | 选型 | 说明 |
| --- | --- | --- |
| 文本嵌入 | `SentenceTransformers` `all-MiniLM-L6-v2` | 轻量、快，CPU/GPU 均可 |
| 图像/文本多模态嵌入 | `open_clip` `ViT-B-32`（`openai` 预训练） | CLIP 经典图文匹配模型 |
| 向量数据库 | `ChromaDB`（持久化嵌入式客户端） | 无需服务器，本地 `.chroma/` 目录 |
| PDF 解析 | `PyMuPDF` (`fitz`) | 逐页提取文本，保留页码 |
| 图像读取 | `Pillow` | 支持 jpg/png/webp/bmp/tiff 等 |
| 深度学习框架 | `PyTorch` + `torchvision` | 有 GPU 时自动使用 CUDA |

### 文本检索流程

1. `PyMuPDF` 逐页提取 PDF 文本。
2. 文本按 500 字符（80 重叠）切块，优先在句号/空格处断开，每块记录 `file_path / title / page / chunk`。
3. `all-MiniLM-L6-v2` 编码为归一化向量，存入 ChromaDB（cosine 空间）。
4. 查询同样编码后做 cosine 相似度检索；默认按文件聚合（取最佳片段），`--pages` 输出原始页码级命中。

### 论文自动分类流程

把每个主题扩写成一段描述性提示（例如 `A scientific paper about CV. CV research paper, CV methods and applications.`），与论文首页 + 第二页文本（截取前 2500 字符）分别做嵌入，取余弦相似度最高的主题作为归属。主题数 3–5 时效果稳定，置信度随 `add_paper` 输出。

### 图像检索流程

`open_clip` 加载 `ViT-B-32 / openai` 权重，图片经 `preprocess` 归一化后 `encode_image` 得到归一化向量存入 ChromaDB；查询文本经 `encode_text` 编码后做 cosine 最近邻，返回 top-k 图片路径与分数。

## 5. 目录结构

```
Experiment2/
├── main.py                 # 统一命令行入口
├── config.py               # 路径、模型名、分块参数
├── paper_manager.py        # PDF 解析 / 分块 / 嵌入 / 检索 / 分类
├── image_manager.py        # CLIP 图像索引 / 以文搜图
├── requirements.txt
├── scripts/
│   └── prepare_data.py     # 下载 50 篇论文 + COCO128
├── data/
│   ├── papers_raw/         # 原始论文 PDF（测试数据）
│   └── images/             # COCO128 图片（测试数据）
├── .chroma/                # ChromaDB 持久化向量库（首次运行生成）
├── docs/
│   └── 演示报告.md          # 运行演示与截图记录
├── README.md
└── Experiment2.md
```

## 6. 演示记录

关键命令的真实运行结果与截图见 [`docs/演示报告.md`](docs/演示报告.md)。
