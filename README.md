# Experiment Repository — 两次实验作业

本仓库包含两次实验作业的完整代码、文档与演示记录：

| 目录 | 实验 | 内容 |
| --- | --- | --- |
| [`Experiment1/`](Experiment1/) | 实验一：带噪声标签检测（多模态模型 / CLIP） | 代码、报告、标注数据、441 张图像 |
| [`Experiment2/`](Experiment2/) | 实验二：本地 AI 智能文献与图像管理助手（多模态 AI Agent） | 代码、README、演示报告、128 张图片 |

每个实验的详细说明见各自的 `README.md`：

- **[Experiment1 README](Experiment1/README.md)**
- **[Experiment2 README](Experiment2/README.md)** · 演示报告：[Experiment2/docs/演示报告.md](Experiment2/docs/演示报告.md)

---

## 目录结构

```
.
├── README.md
├── .gitignore
├── Experiment1/                 # 实验一：噪声标签检测
│   ├── README.md
│   ├── 实验报告.md
│   ├── requirements.txt
│   ├── detect_noisy_labels.py / final_detect.py / rerank.py
│   ├── experiment_1_infos.json / noisy_labels.csv / noisy_labels.json / scores.json
│   ├── Experiment1_Image/       # 441 张输入图片
│   └── 提交/                    # code / results / 实验报告
└── Experiment2/                 # 实验二：本地多模态 AI 助手
    ├── main.py                  # 统一命令行入口
    ├── paper_manager.py / image_manager.py / config.py
    ├── README.md                # 详细使用说明
    ├── requirements.txt
    ├── Experiment2.md           # 作业说明 + 50 篇论文下载链接
    ├── scripts/prepare_data.py  # 下载测试数据（50 篇论文 + COCO128）
    ├── data/images/             # 128 张图片（COCO128）
    └── docs/演示报告.md          # 运行演示与结果
```

## 说明

- **Experiment1** 的数据集（`Experiment1_Image/`，441 张图片）随仓库提交。
- **Experiment2** 的 50 篇论文 PDF（约 569 MB）不随仓库提交，可运行
  `python Experiment2/scripts/prepare_data.py --papers` 从 `Experiment2.md` 附录中的链接
  重新下载；向量库 `.chroma/` 也由 `index_papers` / `index_images` 重新生成。
