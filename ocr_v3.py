# -*- coding: utf-8 -*-
"""
ocr_v3.py
- 円の輪郭(リング)を除去してからOCR
- tagは円内を上下2帯に分割して英数字限定でOCR
- descriptionは円上の領域を段落モードでOCR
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
pytesseract.pytesseract.tesseract_cmd = "C:\\Users\\A92018\\AppData\\Local\\programs\\Tesseract-OCR\\tesseract.exe"

# ---- 入力/出力 ----
ZIP_PATH  = "roi_crops_centered_v2.zip"          # 既存のクロップ画像(2x) [2](https://kwijp-my.sharepoint.com/personal/y_kishine88_kurita-water_com/_layouts/15/download.aspx?UniqueId=5d3ae615-5208-422f-a461-281be64645f3&Translate=false&tempauth=v1.eyJzaXRlaWQiOiI3OWZjZWFkMS1mN2VjLTRkMGEtOGQyZS1lMzU3MzZlY2FkMjAiLCJhcHBfZGlzcGxheW5hbWUiOiJPZmZpY2UgMzY1IFNlYXJjaCBTZXJ2aWNlIiwiYXBwaWQiOiI2NmE4ODc1Ny0yNThjLTRjNzItODkzYy0zZThiZWQ0ZDY4OTkiLCJhdWQiOiIwMDAwMDAwMy0wMDAwLTBmZjEtY2UwMC0wMDAwMDAwMDAwMDAva3dpanAtbXkuc2hhcmVwb2ludC5jb21AYmNmMmQyYTItMmRlZS00MTliLTk3MWYtMjFlNTE3MGZiZjg0IiwiZXhwIjoiMTc1Njg4NTg4MCJ9.CkAKDGVudHJhX2NsYWltcxIwQ1BQRTM4VUdFQUFhRmpKYWQxUXRMWFppVEVVeVdGcEJaR0poV0d0VFFWRXFBQT09CjIKCmFjdG9yYXBwaWQSJDAwMDAwMDAzLTAwMDAtMDAwMC1jMDAwLTAwMDAwMDAwMDAwMAoKCgRzbmlkEgI2NBILCJjS5qKKsLU-EAUaDjIwLjE5MC4xNjYuMTYyKixxYzIwZ0JQNEZTajFtWmFzRHhpdDM3bHM5eUYyOHRjRTZtakU1dFRXUVFNPTCdATgBQhChwghPZVAAMNeC2Zhy9q0HShBoYXNoZWRwcm9vZnRva2VuUgtbImR2Y19jbXAiXWokMDA3ZTg2YjktMDgxMC0xMmYwLWViZjMtNjEyYjEwZDc5Mjk0cikwaC5mfG1lbWJlcnNoaXB8MTAwMzAwMDBhNDUyYmEyZkBsaXZlLmNvbXoBMoIBEgmi0vK87i2bQRGXHyHlFw-_hJIBBue-qeWwmpoBBuWyuOaguaIBHHkua2lzaGluZTg4QGt1cml0YS13YXRlci5jb22qARAxMDAzMDAwMEE0NTJCQTJGsgFNYWxsZmlsZXMud3JpdGUgbXlmaWxlcy53cml0ZSBteWZpbGVzLnJlYWQgY29udGFpbmVyLnNlbGVjdGVkIGFsbHByb2ZpbGVzLnJlYWTIAQE.Sf6xtBMyIjXfKd4jmCVxEHur66Mn8xG_AVZiJmWeOBM&ApiVersion=2.0&web=1)
META_PATH = "roi_crops_centered_v2_meta.json"    # クロップのメタ情報       [3](https://kwijp-my.sharepoint.com/personal/y_kishine88_kurita-water_com/_layouts/15/download.aspx?UniqueId=0dec431a-4fab-473e-97b0-6381adbacaa5&Translate=false&tempauth=v1.eyJzaXRlaWQiOiI3OWZjZWFkMS1mN2VjLTRkMGEtOGQyZS1lMzU3MzZlY2FkMjAiLCJhcHBfZGlzcGxheW5hbWUiOiJPZmZpY2UgMzY1IFNlYXJjaCBTZXJ2aWNlIiwiYXBwaWQiOiI2NmE4ODc1Ny0yNThjLTRjNzItODkzYy0zZThiZWQ0ZDY4OTkiLCJhdWQiOiIwMDAwMDAwMy0wMDAwLTBmZjEtY2UwMC0wMDAwMDAwMDAwMDAva3dpanAtbXkuc2hhcmVwb2ludC5jb21AYmNmMmQyYTItMmRlZS00MTliLTk3MWYtMjFlNTE3MGZiZjg0IiwiZXhwIjoiMTc1Njg4NTg4MCJ9.CkAKDGVudHJhX2NsYWltcxIwQ1BQRTM4VUdFQUFhRmpKYWQxUXRMWFppVEVVeVdGcEJaR0poV0d0VFFWRXFBQT09CjIKCmFjdG9yYXBwaWQSJDAwMDAwMDAzLTAwMDAtMDAwMC1jMDAwLTAwMDAwMDAwMDAwMAoKCgRzbmlkEgI2NBILCKbkuqiKsLU-EAUaDjIwLjE5MC4xNjYuMTYyKixMZHl5c3lZRkVnOXdOdnc5STlRMWVXTS9LT1NrT3dpRkRXN2tFY1lhZlNRPTCdATgBQhChwghPimAAMKnmth5FkGfPShBoYXNoZWRwcm9vZnRva2VuUgtbImR2Y19jbXAiXWokMDA3ZTg2YjktMDgxMC0xMmYwLWViZjMtNjEyYjEwZDc5Mjk0cikwaC5mfG1lbWJlcnNoaXB8MTAwMzAwMDBhNDUyYmEyZkBsaXZlLmNvbXoBMoIBEgmi0vK87i2bQRGXHyHlFw-_hJIBBue-qeWwmpoBBuWyuOaguaIBHHkua2lzaGluZTg4QGt1cml0YS13YXRlci5jb22qARAxMDAzMDAwMEE0NTJCQTJGsgFNYWxsZmlsZXMud3JpdGUgbXlmaWxlcy53cml0ZSBteWZpbGVzLnJlYWQgY29udGFpbmVyLnNlbGVjdGVkIGFsbHByb2ZpbGVzLnJlYWTIAQE.ctihTNt4XA38hGQV8zkUtrsfn_FBpBjpT-NwTcugH2A&ApiVersion=2.0&web=1)
OUT_JSON  = "output_with_text_ocr_v3.json"

# ---- OCR 設定 ----
LANG_TAG   = "eng"        # tagは英数字のみ
LANG_DESC  = "jpn+eng"    # descriptionは日英混在
PSM_TAG    = 7            # 単一行
PSM_DESC   = 6            # 複数行
WHITELIST  = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

# ---- 前処理パラメータ ----
BIN_METHOD = "OTSU"       # 'OTSU' or 'ADAPTIVE'
DILATE_K   = 1            # 文字を太らせる(0で無効、1〜2推奨)
CONTRAST_EQ = True        # ヒストグラム平坦化

# 円輪郭の除去：リング幅(円半径に対する比)。過剰に太くすると文字を消しかねないため控え目に
RING_WIDTH_RATIO = 0.06   # 例: 0.06*r_img（最小3px, 最大18pxを後でクリップ）

# tag 上下帯（円内）と description 帯（円上）の比率（画像座標; r_imgは画像上の半径）
TOP_BAND   = (0.70, 0.10)  # (高さ, 上オフセット) ⇒ [cy-0.70r, cy-0.10r]
BOT_BAND   = (0.75, 0.10)  # (高さ, 下オフセット) ⇒ [cy+0.10r, cy+0.85r]
DESC_EDGE  = 1.05          # description下端を cy - 1.05*r_img に設定

def normalize_text(s: str) -> str:
    return unicodedata.normalize("NFKC", s)

def preprocess(gray: np.ndarray) -> np.ndarray:
    # ノイズ除去 → コントラスト調整 → 二値化 →（必要なら）太らせ
    g = cv2.bilateralFilter(gray, 7, 35, 35)
    if CONTRAST_EQ:
        g = cv2.equalizeHist(g)
    if BIN_METHOD.upper() == "ADAPTIVE":
        bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 31, 10)
    else:
        _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    if DILATE_K > 0:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (DILATE_K, DILATE_K))
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k)
    # 黒文字前提でなければ反転
    if (bw == 0).sum() / bw.size < 0.2:
        bw = 255 - bw
    return bw

def draw_ring_kill(gray: np.ndarray, cx_img: float, cy_img: float, r_img: float) -> np.ndarray:
    """ 円周のリング領域を白で上書きして消す（OCR誤読防止） """
    out = gray.copy()
    t = int(max(3, min(18, RING_WIDTH_RATIO * r_img)))  # 3〜18pxにクリップ
    cv2.circle(out, (int(cx_img), int(cy_img)), int(r_img), color=255, thickness=t, lineType=cv2.LINE_AA)
    return out

def tesseract_ocr(bw: np.ndarray, lang: str, psm: int, whitelist: str = None, keep_spaces=False) -> str:
    cfg = f"--oem 3 --psm {psm}"
    if whitelist:
        cfg += f" -c tessedit_char_whitelist={whitelist} -c load_system_dawg=0 -c load_freq_dawg=0"
    text = pytesseract.image_to_string(Image.fromarray(bw), lang=lang, config=cfg)
    text = normalize_text(text)
    if keep_spaces:
        text = re.sub(r"[\t\r\n]+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
    else:
        text = re.sub(r"\s+", "", text)
    return text

def correct_tag(s: str) -> str:
    # よくある誤読の置換
    rep = {'O':'0','o':'0','Q':'0','I':'1','l':'1','|':'1','S':'5','B':'8','Z':'2'}
    s = ''.join(rep.get(ch, ch) for ch in s)
    return s

def merge_tag(top: str, bottom: str) -> str:
    top = re.sub(r'[^A-Z0-9]', '', top.upper())
    bottom = re.sub(r'[^A-Z0-9]', '', bottom.upper())
    top = correct_tag(top); bottom = correct_tag(bottom)
    if top and top[0] in {'I','l','|'}: top = '1' + top[1:]
    if bottom and bottom[0] in {'k'}:   bottom = 'K' + bottom[1:]
    if bottom and bottom[0] in {'R','X','H'}: bottom = 'K' + bottom[1:]
    return (top + bottom).strip()

def clamp(xa, ya, xb, yb, W, H):
    xa, xb = int(max(0, xa)), int(min(W, xb))
    ya, yb = int(max(0, ya)), int(min(H, yb))
    return None if xb <= xa or yb <= ya else (xa, ya, xb, yb)

def ocr_one(img: np.ndarray, item: dict) -> Tuple[str, str]:
    x0, y0, x1, y1 = item["clip_rect"]
    cx, cy = item["center"]
    r      = item["radius"]
    SCALE  = 2.0  # 2xレンダの前提（変更する場合ここも合わせる）

    cx_img = (cx - x0) * SCALE
    cy_img = (cy - y0) * SCALE
    r_img  = r * SCALE

    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1) 円の輪郭を白で塗って消す
    no_ring = draw_ring_kill(gray, cx_img, cy_img, r_img)

    # 2) description領域（画像上端～円上端やや手前）
    desc_rect = clamp(0, 0, W, int(cy_img - DESC_EDGE * r_img), W, H)
    # 3) tag 上/下の帯域（円内）
    th, toff = TOP_BAND
    top_rect = clamp(cx_img - 0.9*r_img, cy_img - th*r_img,
                     cx_img + 0.9*r_img, cy_img - toff*r_img, W, H)
    bh, boff = BOT_BAND
    bot_rect = clamp(cx_img - 0.9*r_img, cy_img + boff*r_img,
                     cx_img + 0.9*r_img, cy_img + (boff+bh)*r_img, W, H)

    # 4) 前処理→OCR
    def run(rect, lang, psm, wl=None, keep_spaces=False):
        if rect is None: return ""
        xa,ya,xb,yb = rect
        roi = no_ring[ya:yb, xa:xb]   # 輪郭消去後の領域
        bw  = preprocess(roi)
        return tesseract_ocr(bw, lang, psm, wl, keep_spaces)

    tag_top = run(top_rect, LANG_TAG, PSM_TAG, WHITELIST, keep_spaces=False)
    tag_bot = run(bot_rect, LANG_TAG, PSM_TAG, WHITELIST, keep_spaces=False)
    tag     = merge_tag(tag_top, tag_bot)

    desc    = run(desc_rect, LANG_DESC, PSM_DESC, keep_spaces=True)
    desc    = desc.replace("〜","~").replace("～","~").replace("MPo","MPa")
    return tag, desc

def main():
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        z.extractall("cropped_images_v3")
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    items = meta["items"]
    out = [{"width": 2384.0, "height": 1684.0}]
    for i, item in enumerate(items, start=1):
        img = cv2.imread(str(Path("cropped_images_v3")/f"circle_{i:02d}.png"), cv2.IMREAD_COLOR)
        if img is None:
            out.append({"center": item["center"], "radius": item["radius"], "tag": "", "description": ""})
            continue
        tag, desc = ocr_one(img, item)
        out.append({"center": item["center"], "radius": item["radius"], "tag": tag, "description": desc})
        print(f"[{i:02d}] tag='{tag}'  desc='{desc[:40]}...'")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
