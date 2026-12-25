"""实验一：基于 CLIP 多模态模型的噪声标签检测。

用法（全局 Python，CPU 推理）：
    python detect_noisy_labels.py --model D:\\My\\Lab_assets\\clip-vit-base-patch32

输出：
    noisy_labels.json  识别出的噪声图片（文件名 + 标注标签 + CLIP 预测的真实标签）
    scores.json        每张图片与其标注标签的吻合度得分与 top-k 候选类别
"""
import argparse
import json
import os
import sys
import time

# 全局 Python 里的 torchvision 与 torch 版本不配套（operator torchvision::nms 不存在），
# 本实验只用 PIL + transformers 的 CLIP，不需要 torchvision，这里将其屏蔽。
sys.modules.setdefault("torchvision", None)

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

ROOT = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(ROOT, "Experiment1_Image")
INFO = os.path.join(ROOT, "experiment_1_infos.json")

TEMPLATES = [
    "a photo of a {}.",
    "a photo of the {}.",
    "a blurry photo of the {}.",
    "a photo of a small {}.",
    "a photo of a large {}.",
    "itap of a {}.",
]


def load_annotations():
    with open(INFO, "r", encoding="utf-8") as f:
        data = json.load(f)
    out = []
    for item in data:
        name = item.get("filename") or item.get("image_name")
        label = item.get("annotation_cls") or item.get("label")
        gt = item.get("source_class")  # 仅合成数据有真值，原题数据没有
        out.append((name, label, gt, bool(item.get("is_noisy", False))))
    return out


def encode_texts(model, proc, texts, device, batch=256):
    embs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            inp = proc(text=texts[i:i + batch], return_tensors="pt", padding=True, truncation=True).to(device)
            # transformers 5.x 的 get_text_features 返回 BaseModelOutputWithPooling，投影后的特征在 pooler_output
            e = model.get_text_features(**inp).pooler_output
            e = e / e.norm(dim=-1, keepdim=True)
            embs.append(e)
    return torch.cat(embs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"D:\My\Lab_assets\clip-vit-base-patch32")
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--limit", type=int, default=0, help="调试用，仅处理前 N 张")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    device = "cpu"
    print(f"device={device} threads={torch.get_num_threads()} model={args.model}", flush=True)

    ann = load_annotations()
    if args.limit:
        ann = ann[:args.limit]
    labels = sorted({lbl for _, lbl, _, _ in ann})
    print(f"images={len(ann)} unique_labels={len(labels)}", flush=True)

    model = CLIPModel.from_pretrained(args.model, local_files_only=True).to(device).eval()
    proc = CLIPProcessor.from_pretrained(args.model, local_files_only=True)
    cache = os.path.join(ROOT, "clip_text_emb.pt")

    # 每个类别用主名称（同义词里第一个）；类别字符串在文本侧用多种模板取平均
    prompts, owner = [], []
    for k, lbl in enumerate(labels):
        short = lbl.split(",")[0].strip()
        for t in TEMPLATES:
            prompts.append(t.format(short))
            owner.append(k)
        if short != lbl:
            prompts.append(TEMPLATES[0].format(lbl))
            owner.append(k)
    print(f"text prompts={len(prompts)}", flush=True)
    t0 = time.time()
    # 文本特征只依赖类别名，缓存起来避免重复计算（按 prompts 数量失效）
    if os.path.exists(cache) and args.limit == 0:
        text_embs = torch.load(cache, map_location="cpu")
        if text_embs.shape[0] != len(prompts):
            text_embs = None
    else:
        text_embs = None
    if text_embs is None:
        text_embs = encode_texts(model, proc, prompts, device)
        if args.limit == 0:
            torch.save(text_embs, cache)
    text_embs = text_embs.to(device)
    owner_t = torch.tensor(owner)
    text_cls = torch.zeros(len(labels), text_embs.shape[1], device=device)
    for k in range(len(labels)):
        e = text_embs[owner_t == k].mean(0)
        text_cls[k] = e / e.norm()
    print(f"text encoded in {time.time() - t0:.1f}s", flush=True)

    scores = []
    t0 = time.time()
    for i in range(0, len(ann), args.batch):
        batch = ann[i:i + args.batch]
        imgs = [Image.open(os.path.join(IMG_DIR, n)).convert("RGB") for n, _, _, _ in batch]
        inp = proc(images=imgs, return_tensors="pt").to(device)
        with torch.no_grad():
            e = model.get_image_features(**inp).pooler_output
            e = e / e.norm(dim=-1, keepdim=True)
            sim = e @ text_cls.t()  # cosine
            probs = (sim * model.logit_scale.exp()).softmax(-1)
        for j, (name, lbl, gt, is_noisy) in enumerate(batch):
            row = sim[j].cpu()
            ci = labels.index(lbl)
            top = torch.topk(row, min(5, len(labels)))
            scores.append({
                "filename": name,
                "annotated_label": lbl,
                "annotated_similarity": float(row[ci]),
                "annotated_prob": float(probs[j, ci]),
                "predicted_label": labels[int(top.indices[0])],
                "predicted_similarity": float(top.values[0]),
                "top5": [(labels[int(k)], round(float(v), 4)) for k, v in zip(top.indices, top.values)],
                "source_class": gt,
                "is_noisy_gt": is_noisy,
            })
        done = min(i + args.batch, len(ann))
        el = time.time() - t0
        print(f"\rprocessed {done}/{len(ann)}  {done / max(el, 1e-6):.1f} img/s  eta {el / done * (len(ann) - done):.0f}s", end="", flush=True)
    print()

    scores.sort(key=lambda r: r["annotated_similarity"])
    noisy = []
    for rank, r in enumerate(scores):
        r["rank_by_annotated_sim"] = rank
        r["is_noisy_candidate"] = rank < args.topk
        if rank < args.topk:
            noisy.append({
                "filename": r["filename"],
                "annotated_label": r["annotated_label"],
                "true_label": r["predicted_label"],
                "annotated_similarity": round(r["annotated_similarity"], 4),
                "predicted_similarity": round(r["predicted_similarity"], 4),
            })

    out = args.out or os.path.join(ROOT, "noisy_labels.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(noisy, f, ensure_ascii=False, indent=2)
    with open(os.path.join(ROOT, "scores.json"), "w", encoding="utf-8") as f:
        json.dump(scores, f, ensure_ascii=False, indent=2)

    # 精度评估（仅合成数据有 ground truth）
    if any(r["is_noisy_gt"] for r in scores) and len(scores) == len(load_annotations()):
        tp = sum(1 for r in scores[:args.topk] if r["is_noisy_gt"])
        fn = sum(1 for r in scores if r["is_noisy_gt"]) - tp
        fp = args.topk - tp
        print(f"\n=== 与合成真值对比: top-{args.topk} 命中 {tp} 个噪声, 漏检 {fn}, 误报 {fp} ===")
        print(f"precision={tp / args.topk:.3f} recall={tp / (tp + fn):.3f}")
        hit = [r for r in scores[:args.topk] if r["is_noisy_gt"] and r["predicted_label"] == r["source_class"]]
        print(f"命中噪声中预测真值类别正确: {len(hit)}/{tp}")

    print(f"\n=== 识别出的 top-{args.topk} 噪声标签（前 20 条） ===")
    for r in noisy[:20]:
        print(f"{r['filename']:34s} 标注: {r['annotated_label'][:38]:38s} -> 真实: {r['true_label']}")
    print(f"\n写入 {out}")


if __name__ == "__main__":
    main()
