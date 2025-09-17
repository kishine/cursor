
import fitz, os
from pathlib import Path
import numpy as np, json, zipfile

pdf_path = 'K1-K0101_K0112_除害HF排水回収設備_REV.3.pdf'
#エンジフローサンプル(チェック済) .pdf'
assert os.path.exists(pdf_path)

doc = fitz.open(pdf_path)
out_dir = Path('roi_crops_centered_v2')
out_dir.mkdir(exist_ok=True)
zoom = 4.0
meta = []

def is_circle_like(d):
    rect = d.get('rect')
    if not rect:
        return False
    w = float(rect.width)
    h = float(rect.height)
    ratio = min(w, h) / max(w, h)
    return 0.98 <= ratio <= 1.02  # 円形に近いかどうか

for page_num, page in enumerate(doc, start=1):
    drawings = page.get_drawings()
    selected = []
    for d in drawings:
        col = d.get('color')
        if not col or sum(col)/3.0 > 0.6:
            continue
        lw = d.get('width') or 0
        if lw > 3.5:
            continue
        rect = d.get('rect')
        if not rect:
            continue
        w = float(rect.width)
        h = float(rect.height)
        if w <= 6 or h <= 6:
            continue
        ratio = min(w, h) / max(w, h)
        if ratio < 0.98:
            continue
        kinds = {it[0] for it in (d.get('items') or [])}
        if 'c' not in kinds and 'qu' not in kinds:
            continue
        if 'r' in kinds or (ratio > 0.95 and ratio < 1.05 and not is_circle_like(d)):
            continue
        if 'qu' in kinds:
            continue
        selected.append((rect.x0 + w/2, rect.y0 + h/2, 0.5 * min(w, h)))

    radii = np.array([r for _, _, r in selected])
    if radii.size:
        bins = np.arange(0, radii.max() + 1, 1.0)
        hist, edges = np.histogram(radii, bins=bins)
        idx = int(hist.argmax())
        peak = (edges[idx] + edges[idx + 1]) / 2
        lo, hi = peak * 0.9, peak * 1.1
        selected = [(cx, cy, r) for (cx, cy, r) in selected if lo <= r <= hi]

    for i, (cx, cy, r) in enumerate(selected, start=1):
        base = 1.4 * r
        line_h = 0.60 * r
        char_w = 0.50 * r

        left_old = base + 1.0 * char_w
        right_old = base + 1.0 * char_w + 1.2 * r
        half_w = 0.5 * (left_old + right_old)

        left_pad = half_w
        right_pad = half_w
        top_pad = base + 4.0 * line_h
        bottom_pad = base + 0.5 * line_h

        rect = fitz.Rect(cx - left_pad, cy - top_pad, cx + right_pad, cy + bottom_pad) & page.rect
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=rect, alpha=False)
        fn = out_dir / f'circle_{page_num:02d}_{i:02d}.png'
        pix.save(str(fn))
        meta.append({
            'page': page_num,
            'index': i,
            'center': [round(cx, 3), round(cy, 3)],
            'radius': round(r, 3),
            'pads': {
                'left': round(left_pad, 3),
                'right': round(right_pad, 3),
                'top': round(top_pad, 3),
                'bottom': round(bottom_pad, 3)
            },
            'clip_rect': [round(rect.x0, 3), round(rect.y0, 3), round(rect.x1, 3), round(rect.y1, 3)]
        })

with open('roi_crops_centered_v2_meta.json', 'w', encoding='utf-8') as f:
    json.dump({'count': len(meta), 'items': meta}, f, ensure_ascii=False, indent=2)

zip_path = Path('roi_crops_centered_v2.zip')
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(out_dir.glob('*.png')):
        z.write(p, arcname=p.name)
