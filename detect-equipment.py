'''
何をしたか（検出ロジックの概要）
PDF 読み込み & ページサイズ取得
添付 PDF を読み込み、ページ矩形から用紙サイズを取得。結果は JSON 先頭のオブジェクト（{"width":..., "height":...}）に書き出しています。1

ベクター図形の走査（PyMuPDF）
page.get_drawings() でベクター描画パスを収集し、以下の条件を満たすものを円候補としました：

ほぼ正円：バウンディングボックスが正方形に近い（短辺/長辺 ≥ 0.98）
曲線を含む：パスにベジェ曲線（'c' / 'qu'）がある
細い輪郭・濃色：線幅 ≲ 3.5pt、ストローク色が黒〜濃いグレー
最小サイズ除外：極小（≦ 6pt）を除外
→ 各候補は 中心＝矩形中心、半径＝最小辺/2 として取得。
サンプル類似度の自動あてはめ（半径クラスター）
抽出した候補の半径ヒストグラムから最頻クラスターを推定し、中心半径 ±10% に入るものを
「サンプルに類似」とみなして採用。採用件数などの統計は detected_stats.json にまとめてあります。
'''
import fitz, json, numpy as np

pdf_path = "エンジフローサンプル(チェック済) .pdf"
doc = fitz.open(pdf_path)
page = doc[0]
drawings = page.get_drawings()

# --- 円候補の抽出 ---
candidates = []
for d in drawings:
    col = d.get("color")
    if not col or sum(col)/3.0 > 0.6:    # 黒〜濃灰のみ
        continue
    lw = d.get("width") or 0
    if lw > 3.5:                         # 細線だけ
        continue

    rect = d.get("rect")
    if not rect:
        continue
    w, h = float(rect.width), float(rect.height)
    if w <= 6 or h <= 6:
        continue

    ratio = min(w, h) / max(w, h)        # 正円らしさ
    if ratio < 0.98:
        continue
    kinds = {it[0] for it in (d.get("items") or [])}
    if "c" not in kinds and "qu" not in kinds:
        continue
    cx, cy = rect.x0 + w/2, rect.y0 + h/2
    r = 0.5 * min(w, h)
    candidates.append((float(cx), float(cy), float(r)))

# --- 半径クラスターから「サンプル類似」を選別 ---
radii = np.array([r for (_,_,r) in candidates])
output_list = [{"width": float(page.rect.width), "height": float(page.rect.height)}]

if radii.size:
    bin_width = 1.0
    bins = np.arange(0, radii.max()+bin_width, bin_width)
    hist, edges = np.histogram(radii, bins=bins)
    peak_idx = int(hist.argmax())
    peak_center = float((edges[peak_idx] + edges[peak_idx+1]) / 2.0)
    tol = 0.10  # ±10%
    lo, hi = peak_center*(1-tol), peak_center*(1+tol)
    for (cx, cy, r) in candidates:
        if lo <= r <= hi:
            output_list.append({"center": [round(cx,3), round(cy,3)], "radius": round(r,3)})

with open("output.json", "w", encoding="utf-8") as f:
    json.dump(output_list, f, ensure_ascii=False, indent=2)
