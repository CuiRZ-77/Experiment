"""离线重排：基于 scores.json 里的相似度做噪声标签检测，不需要重新跑模型。

方法：
1. margin = sim(最匹配类别) - sim(标注类别)。标注错误的图 margin 大。
2. 每个标注类别内做稳健 z 标准化，消除不同类别基线相似度的差异。
3. 综合排序取 top-50。
"""
import json
import os
from collections import defaultdict

import statistics

d = os.path.dirname(os.path.abspath(__file__))
sc = json.load(open(os.path.join(d, "scores.json"), encoding="utf-8"))

# 1) margin
for r in sc:
    r["margin"] = r["predicted_similarity"] - r["annotated_similarity"]

# 2) 按标注类别的稳健 z 分数
by = defaultdict(list)
for r in sc:
    by[r["annotated_label"]].append(r["annotated_similarity"])
med = {k: statistics.median(v) for k, v in by.items()}
mad = {k: statistics.median([abs(x - med[k]) for x in v]) or 1e-6 for k, v in by.items()}
for r in sc:
    a = r["annotated_similarity"]
    r["z"] = (a - med[r["annotated_label"]]) / (1.4826 * mad[r["annotated_label"]])

# 综合分：z 越小越可疑，margin 越大越可疑。两路排序取排名平均。
import scipy.stats as st
z_rank = st.rankdata([-r["z"] for r in sc])
m_rank = st.rankdata([-r["margin"] for r in sc])
for r, zr, mr in zip(sc, z_rank, m_rank):
    r["combined_rank"] = (zr + mr) / 2

sc.sort(key=lambda r: r["combined_rank"])
TOP = 50
noisy = []
for rank, r in enumerate(sc[:TOP], 1):
    noisy.append({
        "filename": r["filename"],
        "annotated_label": r["annotated_label"],
        "true_label": r["predicted_label"],
        "margin": round(r["margin"], 4),
        "z": round(r["z"], 2),
    })

with open(os.path.join(d, "noisy_labels.json"), "w", encoding="utf-8") as f:
    json.dump(noisy, f, ensure_ascii=False, indent=2)

# 评估
gt = [r for r in sc if r.get("is_noisy_gt")]
if gt:
    tp = sum(1 for r in sc[:TOP] if r["is_noisy_gt"])
    n_gt = len(gt)
    hit_true = sum(1 for r in sc[:TOP] if r["is_noisy_gt"] and r["predicted_label"] == r["source_class"])
    print(f"top-{TOP}: 命中噪声 {tp}/{TOP}  precision={tp/TOP:.3f}  recall={tp/n_gt:.3f}  (共 {n_gt} 个真噪声)")
    print(f"命中噪声中预测出正确真实类别: {hit_true}/{tp}")

# 各方法的单独表现
for name, key, rev in [("margin", "margin", True), ("z-score", "z", False), ("annotated_sim", "annotated_similarity", False)]:
    s2 = sorted(sc, key=lambda r: r[key], reverse=rev)
    tp2 = sum(1 for r in s2[:TOP] if r["is_noisy_gt"])
    print(f"  仅用 {name}: 命中 {tp2}/{TOP}")

print("\n=== top-50 噪声标签 ===")
for i, r in enumerate(noisy, 1):
    ok = "√" if r["annotated_label"] != r["true_label"] else " "
    print(f"{i:2d}. {r['filename']:38s} {r['annotated_label'][:26]:26s} -> {r['true_label'][:26]:26s} margin={r['margin']:+.3f} {ok}")
