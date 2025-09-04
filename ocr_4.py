# -*- coding: utf-8 -*-
"""
ocr_v4.py
- 円輪郭を消してからOCR
- 上段は {1LIA, 1PI, 1FI} の中から最短編集距離で強制選択
- 下段は 'K1' 固定開始、以降は数値主体＋末尾英字を正規化
- OTSUでNGならADAPTIVE + psm再試行
- クロップは『左右中央寄せ・上4行/下0.5行』の v2 を使用
"""

import os, json, re, zipfile, unicodedata
from pathlib import Path
from typing import Tuple
import numpy as np
import cv2
from PIL import Image
import pytesseract

# ▼ 必要なら Windows で Tesseract のパスを指定
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
pytesseract.pytesseract.tesseract_cmd = r"C:\Users\A92018\AppData\Local\programs\Tesseract-OCR\tesseract.exe"
data_path = r"C:\Users\A92018\AppData\Local\programs\Tesseract-OCR\tessdata"
config = "--tessdata-dir " + data_path
# 1) tag（1 行、英数字のみ・ホワイトリスト）
cfg_tag = f'--tessdata-dir "{data_path}" --oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
tag = pytesseract.image_to_string(img_tag, lang="eng", config=cfg_tag)

# 2) description（複数行、日英）
cfg_desc = f'--tessdata-dir "{data_path}" --oem 3 --psm 6'
description = pytesseract.image_to_string(img_desc, lang="jpn+eng", config=cfg_desc)

ZIP_PATH  = "roi_crops_centered_v2.zip"          # 画像ZIP（左右中央寄せ）  ← 既存の成果物を使用
META_PATH = "roi_crops_centered_v2_meta.json"    # メタ                        ← 既存の成果物を使用
OUT_JSON  = "output_with_text_ocr_v4.json"

PAGE_W, PAGE_H = 2384.0, 1684.0

# --- ルール ---
TOP_CHOICES = ["1LIA", "1PI", "1FI"]   # 上段はこの3種に強制マッピング
LANG_TAG   = "eng"                     # 英数字のみ
LANG_DESC  = "jpn+eng"
PSM_TAG_PRIMARY   = 7                  # 単一行
PSM_TAG_FALLBACK  = 13                 # raw line
PSM_DESC          = 6                  # 段落

WHITELIST_TOP = "1LIAFPI"
WHITELIST_BOT = "K0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# 前処理
BIN_METHODS = ["OTSU", "ADAPTIVE"]     # 順に試行
DILATE_K    = 1                        # 文字太らせ（0,1,2で調整）

RING_WIDTH_RATIO = 0.06                # 円リングの消去太さ (3〜18pxにクリップ)
TOP_BAND   = (0.70, 0.10)              # [cy-0.70r, cy-0.10r]
BOT_BAND   = (0.75, 0.10)              # [cy+0.10r, cy+0.85r]
DESC_EDGE  = 1.05                      # description下端 y = cy - 1.05*r

def norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s)

def rep_common(s: str) -> str:
    table = {'O':'0','o':'0','Q':'0','I':'1','l':'1','|':'1','S':'5','B':'8','Z':'2'}
    return ''.join(table.get(ch, ch) for ch in s)

def edit_distance(a: str, b: str) -> int:
    a, b = a.upper(), b.upper()
    dp = list(range(len(b)+1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = min(
                dp[j] + 1,
                dp[j-1] + 1,
                prev + (ca != cb)
            )
            prev = cur
    return dp[-1]

def best_top(s: str) -> str:
    s = re.sub(r'[^A-Z0-9]', '', norm(s.upper()))
    s = rep_common(s)
    # '1' を先頭に強制
    if not s.startswith('1') and s:
        if s[0] in {'I','l','|'}:
            s = '1' + s[1:]
        else:
            s = '1' + s
    # 候補の中で最短編集距離
    cand = min(TOP_CHOICES, key=lambda t: edit_distance(s, t))
    return cand

def fix_bottom(s: str) -> str:
    s = re.sub(r'[^A-Z0-9]', '', norm(s.upper()))
    s = rep_common(s)
    if not s.startswith('K'): s = 'K' + s[1:] if s else 'K'
    if len(s) < 2 or s[1] != '1':
        s = 'K1' + s[2:] if len(s) >= 2 else 'K1'
    # 以降は数字主体、末尾に英字が1つ付くことが多い→ 数字以外は末尾1文字を除き削る
    body = re.sub(r'[^0-9]', '', s[2:])  # K1 の後
    tail = ''
    m = re.search(r'[A-Z]$', s)
    if m: tail = m.group(0)
    # 桁が足りないときの救済（OCR取りこぼし）: 最低3桁は確保
    if len(body) < 3:
        body = body.ljust(3, '0')
    return 'K1' + body + tail

def preprocess(gray: np.ndarray, method: str) -> np.ndarray:
    g = cv2.bilateralFilter(gray, 7, 35, 35)
    if method == "ADAPTIVE":
        bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 31, 10)
    else:
        _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    if DILATE_K > 0:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (DILATE_K, DILATE_K))
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k)
    # 黒文字を前提、黒が少なければ反転
    if (bw == 0).sum() / bw.size < 0.2:
        bw = 255 - bw
    return bw

def draw_ring_kill(gray: np.ndarray, cx_img: float, cy_img: float, r_img: float) -> np.ndarray:
    out = gray.copy()
    t = int(max(3, min(18, RING_WIDTH_RATIO * r_img)))
    cv2.circle(out, (int(cx_img), int(cy_img)), int(r_img), color=255, thickness=t, lineType=cv2.LINE_AA)
    return out

def ocr_once(bw: np.ndarray, lang: str, psm: int, whitelist: str = None) -> str:
    cfg = f"--oem 3 --psm {psm}"
    if whitelist:
        cfg += f" -c tessedit_char_whitelist={whitelist} -c load_system_dawg=0 -c load_freq_dawg=0"
    return norm(pytesseract.image_to_string(Image.fromarray(bw), lang=lang, config=cfg))

def run_ocr_with_fallback(gray: np.ndarray, lang: str, psm_primary: int, psm_fallback: int, whitelist: str, keep_spaces=False) -> str:
    text = ""
    for method in BIN_METHODS:
        bw = preprocess(gray, method)
        # primary
        text = ocr_once(bw, lang, psm_primary, whitelist)
        if re.search(r"[A-Za-z0-9]", text):
            break
        # fallback
        text = ocr_once(bw, lang, psm_fallback, whitelist)
        if re.search(r"[A-Za-z0-9]", text):
            break
    if keep_spaces:
        text = re.sub(r"[\t\r\n]+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
    else:
        text = re.sub(r"\s+", "", text)
    return text

def clamp(xa, ya, xb, yb, W, H):
    xa, xb = int(max(0, xa)), int(min(W, xb))
    ya, yb = int(max(0, ya)), int(min(H, yb))
    return None if xb <= xa or yb <= ya else (xa, ya, xb, yb)

def ocr_one(img: np.ndarray, item: dict):
    x0, y0, x1, y1 = item["clip_rect"]
    cx, cy = item["center"]
    r      = item["radius"]
    SCALE  = 2.0  # 2xレンダの前提

    cx_img = (cx - x0) * SCALE
    cy_img = (cy - y0) * SCALE
    r_img  = r * SCALE

    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    no_ring = draw_ring_kill(gray, cx_img, cy_img, r_img)

    th, toff = TOP_BAND
    top_rect = clamp(cx_img - 0.9*r_img, cy_img - th*r_img,
                     cx_img + 0.9*r_img, cy_img - toff*r_img, W, H)
    bh, boff = BOT_BAND
    bot_rect = clamp(cx_img - 0.9*r_img, cy_img + boff*r_img,
                     cx_img + 0.9*r_img, cy_img + (boff+bh)*r_img, W, H)
    desc_rect = clamp(0, 0, W, int(cy_img - 1.05*r_img), W, H)

    def crop(rect):
        if rect is None: return None
        xa,ya,xb,yb = rect
        return no_ring[ya:yb, xa:xb]

    # OCR 上段（英字限定, psm切替）
    top_img = crop(top_rect)
    top_raw = run_ocr_with_fallback(top_img, LANG_TAG, PSM_TAG_PRIMARY, PSM_TAG_FALLBACK, WHITELIST_TOP) if top_img is not None else ""
    top = best_top(top_raw)

    # OCR 下段（英数字, psm切替）→ 正規化で 'K1...' を強制
    bot_img = crop(bot_rect)
    bot_raw = run_ocr_with_fallback(bot_img, LANG_TAG, PSM_TAG_PRIMARY, PSM_TAG_FALLBACK, WHITELIST_BOT) if bot_img is not None else ""
    bottom  = fix_bottom(bot_raw)

    # description（段落, jpn+eng）
    desc_img = crop(desc_rect)
    desc_raw = run_ocr_with_fallback(desc_img, LANG_DESC, PSM_DESC, PSM_DESC, None, keep_spaces=True) if desc_img is not None else ""
    desc = (desc_raw.replace("〜","~").replace("～","~").replace("MPo","MPa"))

    return top+bottom, desc

def main():
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        z.extractall("cropped_images_v4")
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    out = [{"width": PAGE_W, "height": PAGE_H}]
    for i, item in enumerate(meta["items"], start=1):
        img = cv2.imread(str(Path("cropped_images_v4")/f"circle_{i:02d}.png"))
        if img is None:
            out.append({"center": item["center"], "radius": item["radius"], "tag": "", "description": ""})
            continue
        tag, desc = ocr_one(img, item)
        out.append({"center": item["center"], "radius": item["radius"], "tag": tag, "description": desc})
        print(f"[{i:02d}] tag='{tag}' desc='{desc[:50]}...'")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
