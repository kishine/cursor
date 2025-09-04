# -*- coding: utf-8 -*-
"""
改善版 OCR パイプライン
- 左右中央寄せ・上4行/下0.5行のクロップ(2x)を利用
- 画像側で 3x/4x へリレンダはできないため、ここでは前処理と領域分割で精度を底上げ
- tag: 円内を上下2分割して行モードでOCR + 英数字ホワイトリスト + 事後補正
- description: 円の上側領域のみを段落モードでOCR
"""

import os, io, json, re, zipfile, unicodedata
from pathlib import Path
from typing import Tuple
import numpy as np
from PIL import Image
import cv2
import pytesseract

# ▶ 環境に合わせて必要ならパス指定（Windows 例）
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
pytesseract.pytesseract.tesseract_cmd = "C:\\Users\\A92018\\AppData\\Local\\programs\\Tesseract-OCR\\tesseract.exe"

# ---- 設定 ----
ZIP_PATH  = "roi_crops_centered_v2.zip"          # 画像ZIP（左右中央寄せ）
META_PATH = "roi_crops_centered_v2_meta.json"    # メタ情報
OUT_JSON  = "output_with_text_ocr_v2.json"

# OCRパラメータ（必要に応じて調整）
LANG_TAG  = "eng"        # tag は英数字のみ想定
LANG_DESC = "jpn+eng"    # description は日英混在
PSM_TAG   = 7            # 単一行
PSM_DESC  = 6            # 複数行
WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

# 画像前処理パラメータ
BIN_METHOD = "OTSU"      # 'OTSU' or 'ADAPTIVE'
DILATE_K   = 1           # 文字を太らせる核のサイズ（0で無効）
CONTRAST_EQ = True       # ヒストグラム平坦化の有無

# 円内での tag 上下帯の比率（画像座標に変換後の r_img で指定）
TOP_BAND   = (0.70, 0.10)   # (高さ, 上オフセット) 例: 高さ0.70*r、上端=cy-0.70*r ～ 下端=cy-0.10*r
BOT_BAND   = (0.75, 0.10)   # (高さ, 下オフセット) 例: cy+0.10*r ～ cy+0.85*r
# description は画像上端 ～ (cy - 1.05*r) までを想定

def normalize_text(s: str) -> str:
    # 全角→半角, 結合文字正規化
    s = unicodedata.normalize("NFKC", s)
    return s

def preprocess_for_ocr(img: np.ndarray) -> np.ndarray:
    # 入力: BGR or GRAY
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    # 軽い平滑化（ノイズ低減）
    gray = cv2.bilateralFilter(gray, 7, 35, 35)

    # ヒストグラム平坦化
    if CONTRAST_EQ:
        gray = cv2.equalizeHist(gray)

    # 二値化
    if BIN_METHOD.upper() == "ADAPTIVE":
        bw = cv2.adaptiveThreshold(gray, 255,
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 31, 10)
    else:
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)

    # 文字を少し太らせる（細線フォント対策）
    if DILATE_K > 0:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (DILATE_K, DILATE_K))
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k)

    # 黒文字前提：黒地・白字の場合は反転（黒画素カウントで判断）
    black_ratio = (bw == 0).sum() / bw.size
    if black_ratio < 0.2:  # 黒が少なすぎる → 反転
        bw = 255 - bw
    return bw

def tesseract_ocr(img: np.ndarray, lang: str, psm: int, whitelist: str = None) -> str:
    config = f"--oem 3 --psm {psm}"
    if whitelist:
        config += f" -c tessedit_char_whitelist={whitelist} -c load_system_dawg=0 -c load_freq_dawg=0"
    pil = Image.fromarray(img)
    text = pytesseract.image_to_string(pil, lang=lang, config=config)
    return normalize_text(text)

def correct_commons_for_tag(s: str) -> str:
    # よくある誤読を置換（安全側）
    rep = {
        'O': '0', 'o': '0',
        'I': '1', 'l': '1', '|': '1',
        'S': '5',
        'B': '8',
        'Z': '2',
        'Q': '0'
    }
    out = []
    for ch in s:
        out.append(rep.get(ch, ch))
    return ''.join(out)

def validate_and_merge_tag(top: str, bottom: str) -> str:
    # 上段：^1[A-Z]{1,3}$ を期待、下段：^K\\d{5}[A-Z]?$ を期待
    top = re.sub(r'[^A-Z0-9]', '', top.upper())
    bottom = re.sub(r'[^A-Z0-9]', '', bottom.upper())
    # 先に共通置換
    top = correct_commons_for_tag(top)
    bottom = correct_commons_for_tag(bottom)

    # 上段が '1' 始まりでなければ補正（I,l → 1）
    if not top.startswith('1') and top:
        if top[0] in {'I','l','|'}:
            top = '1' + top[1:]
    # 下段が 'K' 始まりでなければ補正（稀に 'R','X' などに誤読）
    if not bottom.startswith('K') and bottom:
        if bottom[0] in {'R','X','H'}:
            bottom = 'K' + bottom[1:]
        elif bottom[0] in {'k'}:
            bottom = 'K' + bottom[1:]
    # 長さの粗チェック（柔らかく）
    if len(top) < 2 or len(top) > 4:
        # 再度強めに A/Z 以外を削る
        top = re.sub(r'[^A-Z0-9]', '', top)[:4]
    if len(bottom) < 3 or len(bottom) > 8:
        bottom = re.sub(r'[^A-Z0-9]', '', bottom)[:8]

    return (top + bottom).strip()

def extract_rois_and_ocr(img_path: Path, item: dict) -> Tuple[str, str]:
    """
    img_path: クロップ画像（2xで出力したPNG）
    item: meta.json の items[n]
        - center: [cx, cy]（ページ座標）
        - radius: r（ページ座標）
        - clip_rect: [x0,y0,x1,y1]（ページ座標の切り出し矩形）
    """
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        return "", ""

    x0, y0, x1, y1 = item["clip_rect"]
    cx, cy = item["center"]
    r  = item["radius"]

    # 画像内の円中心・半径（px）：レンダリングは 2x（※変更時はここを変える）
    SCALE = 2.0
    cx_img = (cx - x0) * SCALE
    cy_img = (cy - y0) * SCALE
    r_img  = r * SCALE

    H, W = img.shape[:2]

    def clamp_rect(xa, ya, xb, yb):
        xa, xb = int(max(0, xa)), int(min(W, xb))
        ya, yb = int(max(0, ya)), int(min(H, yb))
        if xb <= xa or yb <= ya:
            return None
        return (xa, ya, xb, yb)

    # --- tag 上段帯 ---
    th, toff = TOP_BAND
    top_rect = clamp_rect(
        cx_img - 0.9*r_img, cy_img - th*r_img,
        cx_img + 0.9*r_img, cy_img - toff*r_img
    )
    # --- tag 下段帯 ---
    bh, boff = BOT_BAND
    bot_rect = clamp_rect(
        cx_img - 0.9*r_img, cy_img + boff*r_img,
        cx_img + 0.9*r_img, cy_img + (boff+bh)*r_img
    )
    # --- description 領域（画像上端～円上端の少し上まで） ---
    desc_rect = clamp_rect(
        0, 0,
        W, int(cy_img - 1.05*r_img)
    )

    # OCR 実行ヘルパ
    def run_ocr(rect, lang, psm, whitelist=None, keep_spaces=False):
        if rect is None:
            return ""
        xa, ya, xb, yb = rect
        roi = img[ya:yb, xa:xb]
        bw = preprocess_for_ocr(roi)
        txt = tesseract_ocr(bw, lang=lang, psm=psm, whitelist=whitelist)
        if keep_spaces:
            # 複数スペースは1つに正規化、改行はスペース化
            txt = re.sub(r"[\\t\\r\\n]+", " ", txt)
            txt = re.sub(r"\\s+", " ", txt).strip()
        else:
            # tag 用：スペース除去
            txt = re.sub(r"\\s+", "", txt)
        return txt

    # tag（上下） → 事後マージ
    tag_top = run_ocr(top_rect, LANG_TAG, PSM_TAG, WHITELIST, keep_spaces=False)
    tag_bot = run_ocr(bot_rect, LANG_TAG, PSM_TAG, WHITELIST, keep_spaces=False)
    tag = validate_and_merge_tag(tag_top, tag_bot)

    # description
    desc = run_ocr(desc_rect, LANG_DESC, PSM_DESC, whitelist=None, keep_spaces=True)
    # よく使う置換（例）
    desc = desc.replace("〜", "~").replace("～", "~").replace("MPo", "MPa")
    desc = desc.replace("m3/h", "m3/h")  # 念のため維持
    desc = normalize_text(desc)

    return tag, desc

def main():
    # 展開
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        z.extractall("cropped_images_v2")

    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    result = [{"width": 2384.0, "height": 1684.0}]  # 既知の用紙サイズ
    items = meta["items"]

    for i, item in enumerate(items, start=1):
        img_path = Path("cropped_images_v2") / f"circle_{i:02d}.png"
        tag, desc = extract_rois_and_ocr(img_path, item)
        result.append({
            "center": item["center"],
            "radius": item["radius"],
            "tag": tag,
            "description": desc
        })
        print(f"[{i:02d}] tag='{tag}'  desc='{desc[:40]}...'")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
