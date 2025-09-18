# text_from_pdf.py

from hashlib import sha3_224
import fitz
import json
import math
from glob import glob
import os

def segment_length(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

def is_horizontal_or_vertical(p1, p2, tol=1e-2):
    return abs(p1[0] - p2[0]) < tol or abs(p1[1] - p2[1]) < tol

def segments_intersect(a1, a2, b1, b2):
    def ccw(p1, p2, p3):
        return (p3[1]-p1[1]) * (p2[0]-p1[0]) > (p2[1]-p1[1]) * (p3[0]-p1[0])
    return ccw(a1, b1, b2) != ccw(a2, b1, b2) and ccw(a1, a2, b1) != ccw(a1, a2, b2)

def find_arrow_triplets(segments):
    # segments: list of dicts with 'p1', 'p2' as (x, y) tuples
    target_segments = [s for s in segments if 6.7 <= segment_length(s['p1'], s['p2']) <= 6.8]
    print(f"target_segment: {len(target_segments)}")
    triplets = []

    for i in range(len(target_segments)):
        for j in range(i + 1, len(target_segments)):
            s1 = target_segments[i]
            s2 = target_segments[j]
            common = None  # ← ここで初期化
            for pt1 in [s1['p1'], s1['p2']]:
                for pt2 in [s2['p1'], s2['p2']]:
                    if pt1 == pt2:
                        common = pt1
            if not common:
                continue
            nc1 = s1['p1'] if s1['p2'] == common else s1['p2']
            nc2 = s2['p1'] if s2['p2'] == common else s2['p2']
            for s3 in segments:
                if s3 in [s1, s2]:
                    continue
                if is_horizontal_or_vertical(s3['p1'], s3['p2']):
                    if segments_intersect(nc1, nc2, s3['p1'], s3['p2']):
                        triplets.append({
                            'segment1': s1,
                            'segment2': s2,
                            'intersecting_segment': s3
                        })
                        break
    print(f"triplets: {len(triplets)}")
    return triplets

def draw_arrows(arrows, fname):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(9, 6))
    for arr in arrows:
        s1 = arr["segment1"]
        s2 = arr["segment2"]
        iseg = arr["intersecting_segment"]
        plt.plot([s1["p1"][0], s1["p2"][0]], [s1["p1"][1], s1["p2"][1]], color="red")
        plt.plot([s2["p1"][0], s2["p2"][0]], [s2["p1"][1], s2["p2"][1]], color="red")
        plt.plot([iseg["p1"][0], iseg["p2"][0]], [iseg["p1"][1], iseg["p2"][1]], color="green")
    plt.savefig(fname)
    plt.close()


files = glob("*REV9_v9.pdf")
output_json = "text_from_pdf.json"
arrows_json = "arrows_from_pdf.json"

def sk_cluster(blocks):
    from sklearn.cluster import DBSCAN
    import numpy as np

    coords = np.array([[b["x0"], b["y0"]] for b in blocks])
    # DBSCANでクラスタリング（epsは距離しきい値、単位はpt）
    db = DBSCAN(eps=20, min_samples=1).fit(coords)
    labels = db.labels_

    # クラスタごとにグループ化
    grouped_blocks = {}
    for label, block in zip(labels, blocks):
        grouped_blocks.setdefault(label, []).append(block)

    # 結果表示
    for label, group in grouped_blocks.items():
        #print(f"\n--- Cluster {label} ---")
        for b in group:
            #print(f"({b['x0']}, {b['y0']}) → {b['text'].strip()}")
            pass

pdf_arrows = []
for file in files:
    lines = []
    types = []
    pdf = fitz.open(file)
    for page in pdf:
        blocks = page.get_text("blocks")
        drawings = page.get_drawings()
        for obj in drawings:
            items = obj["items"]
            for item in items:
                if item[0] not in types:
                    types.append(item[0])
                if (item[0] == 'l'):
                    # pdf は [(v1,h1), (v2,h2)] = [(y1,x1), (y2,x2)]
                    lines.append({"p1": [item[1][1], item[1][0]], "p2": [item[2][1], item[2][0]]})
                #else: print(obj["items"])
    pdf.close()
    print(f"Types: {types}")
    arrows = find_arrow_triplets(lines)
    png = os.path.basename(file)[:3]+"png"
    draw_arrows(arrows, png)
    pdf_arrows.append([os.path.basename(file), arrows])
with open(arrows_json, "w", encoding='utf-8') as f:
    json.dump(arrows, f, ensure_ascii=False, indent=2)

# x座標（横方向）でソート → 同じxならy座標（縦方向）でソート
sorted_blocks = sorted(blocks, key=lambda b: (b[1], -b[0]))

output = []
# ソート後のテキスト表示
for block in sorted_blocks:
    x0, y0, x1, y1, text, *_ = block
    text = text.strip()
    if "1310" not in text[:4]:
        if "1PI" in text[:3]:
            text = text.replace(chr(10), '')[:11]
        if chr(10) not in text.strip():
            #print(f"({x0:.1f}, {y0:.1f}) → {text.strip()}")
            output.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "text": text})
with open(output_json, "w", encoding='utf-8') as f:
    json.dump(output, f, ensure_ascii=False, indent=2)
sk_cluster(output)
