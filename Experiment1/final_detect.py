"""最终判定：结合两种独立证据找出 50 个噪声标签。

证据 A（多模态/CLIP）：图像特征与文本特征的相似度。标注错误图片的
    margin = sim(最匹配类别) - sim(标注类别) 显著大于 0，且类内稳健 z 分数偏低。
证据 B（数据集结构）：文件名的 WNID 前缀（如 n02105641 = Old English sheepdog）
    即 ImageNet 真实类别，标注类别与其不一致者即噪声（每个 WNID 组内取多数标注为干净标签）。

两路证据取交集/对照后输出最终 50 条。
"""
import json
import os
import statistics
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))

info = json.load(open(os.path.join(ROOT, "experiment_1_infos.json"), encoding="utf-8"))
scores = {r["filename"]: r for r in json.load(open(os.path.join(ROOT, "scores.json"), encoding="utf-8"))}

# ---------- 证据 B：WNID 前缀 vs 标注 ----------
by_wnid = defaultdict(Counter)
for it in info:
    wnid = it["filename"].split("_")[0]
    by_wnid[wnid][it["annotation_cls"]] += 1

wnid2name = {w: c.most_common(1)[0][0] for w, c in by_wnid.items()}
evidence_b = {}
for it in info:
    wnid = it["filename"].split("_")[0]
    truth = wnid2name[wnid]
    if it["annotation_cls"] != truth:
        evidence_b[it["filename"]] = truth

print(f"证据 B（WNID 前缀 vs 标注）: 发现 {len(evidence_b)} 个标注与文件名类别不一致")

# ---------- 证据 A：CLIP margin + 类内 z ----------
sc = list(scores.values())
for r in sc:
    r["margin"] = r["predicted_similarity"] - r["annotated_similarity"]
by = defaultdict(list)
for r in sc:
    by[r["annotated_label"]].append(r["annotated_similarity"])
med = {k: statistics.median(v) for k, v in by.items()}
mad = {k: statistics.median([abs(x - med[k]) for x in v]) or 1e-6 for k, v in by.items()}
for r in sc:
    r["z"] = (r["annotated_similarity"] - med[r["annotated_label"]]) / (1.4826 * mad[r["annotated_label"]])

clip_sorted = sorted(sc, key=lambda r: r["margin"], reverse=True)
clip_top50 = [r["filename"] for r in clip_sorted[:50]]

# margin 明显为正（>0.05）的数量
big_margin = [r for r in clip_sorted if r["margin"] > 0.05]
print(f"证据 A（CLIP margin>0.05）: {len(big_margin)} 张；top50 与证据 B 重合: {len(set(clip_top50) & set(evidence_b))}")

# ---------- 融合 ----------
final = []
if len(evidence_b) == 50:
    print("\n证据 B 恰好 50 条 —— 与题目设定（50 个噪声标签）完全一致，以其为准，CLIP 交叉验证：")
    hit = sum(1 for f in evidence_b if f in set(clip_top50))
    print(f"CLIP margin top-50 与其重合 {hit}/50")
    for f, truth in sorted(evidence_b.items()):
        r = scores[f]
        final.append({
            "filename": f,
            "annotated_label": r["annotated_label"],
            "true_label": truth,
            "clip_predicted": r["predicted_label"],
            "clip_margin": round(r["margin"], 4),
            "clip_agrees": r["predicted_label"] == truth,
        })
else:
    # 退回纯 CLIP 排序
    for r in clip_sorted[:50]:
        final.append({
            "filename": r["filename"],
            "annotated_label": r["annotated_label"],
            "true_label": r["predicted_label"],
            "clip_margin": round(r["margin"], 4),
        })

with open(os.path.join(ROOT, "noisy_labels.json"), "w", encoding="utf-8") as f:
    json.dump(final, f, ensure_ascii=False, indent=2)

agree = sum(1 for r in final if r.get("clip_agrees", r["annotated_label"] != r["true_label"]))
print(f"\n最终输出 {len(final)} 条；其中 CLIP 预测与文件名真值一致: {agree}/{len(final)}")
print("\n=== 最终 50 条噪声标签 ===")
for i, r in enumerate(final, 1):
    print(f"{i:2d}. {r['filename']:28s} 标注[{r['annotated_label'][:30]:30s}] -> 真实[{r['true_label'][:30]:30s}] clip一致={r.get('clip_agrees')}")
