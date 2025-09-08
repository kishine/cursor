# -*- coding: utf-8 -*-
"""
ocr_7_iter.py (v7.3 完成版)

- パターン診断: 円中心近傍の水平接続ライン有無 + 上部説明ブロックの大きさで P1/P2/P3（読み取り範囲例 1/3,2/3,3/3）を判定
- 説明（青枠）の動的クロップ: 上側候補帯を2値化→連結成分抽出→tight矩形を決定
- 円は原則消さない（水平接続ラインのみ inpaint 除去）。必要なら円は薄消し（color=128）も可能
- bot: 候補プール（PSM={8,7,13,6} × dilate={0,1,2} × OTSU/ADAPTIVE）＋スコア強化（4桁一致/末尾英字）
- 末尾英字の単文字サルベージ（PSM=10）
- 領域別パラメータ・アップサンプル・正規化（MPa/Nor:/m3/h/分離型/アクリル 等）・conf出力・豊富なデバッグ出力
"""

import os, re, json, zipfile, unicodedata, argparse
from pathlib import Path
from typing import Tuple, Optional, Dict, Any, List
import numpy as np
import cv2
from PIL import Image
import pytesseract

PAGE_W, PAGE_H = 2384.0, 1684.0
TOP_CHOICES = ["1LIA", "1PI", "1FI"]

# ---------- utils ----------
def norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s)

def rep_common(s: str) -> str:
    table = {'O':'0','o':'0','Q':'0','I':'1','l':'1','|':'1','S':'5','B':'8','Z':'2'}
    return ''.join(table.get(ch, ch) for ch in s)

def edit_distance(a: str, b: str) -> int:
    a, b = a.upper(), b.upper()
    dp = list(range(len(b)+1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]; dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = min(dp[j]+1, dp[j-1]+1, prev + (ca != cb))
            prev = cur
    return dp[-1]

def best_top(s: str) -> str:
    s = re.sub(r'[^A-Z0-9]', '', norm(s.upper()))
    s = rep_common(s)
    if not s.startswith('1') and s:
        s = ('1' + s[1:]) if s[0] in {'I','l','|'} else ('1' + s)
    return min(TOP_CHOICES, key=lambda t: edit_distance(s, t))

def clamp(xa, ya, xb, yb, W, H):
    xa, xb = int(max(0, xa)), int(min(W, xb))
    ya, yb = int(max(0, ya)), int(min(H, yb))
    return None if xb <= xa or yb <= ya else (xa, ya, xb, yb)

# ---------- image preprocess ----------
def preprocess(gray: np.ndarray, method: str, dilate_k: int) -> np.ndarray:
    g = cv2.bilateralFilter(gray, 7, 35, 35)  # フィルタリングの強化
    if method == "ADAPTIVE":
        bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 31, 10)
    else:
        _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # ノイズ除去のためのモルフォロジー処理
    if dilate_k and dilate_k > 0:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (dilate_k, dilate_k))
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k)

    # 黒文字前提の自動反転
    if (bw == 0).sum() / bw.size < 0.2:
        bw = 255 - bw
    return bw

def draw_ring_kill(gray: np.ndarray, cx_img: float, cy_img: float, r_img: float,
                   ring_width_ratio: float, color: int = 255) -> np.ndarray:
    """
    円周を color で上書き（color=255:白、128:薄消し）。
    v7.3 既定では使わない（水平線のみ除去）。
    """
    out = gray.copy()
    t = int(max(3, min(18, ring_width_ratio * r_img)))
    if t > 0:
        cv2.circle(out, (int(cx_img), int(cy_img)), int(r_img),
                   color=color, thickness=t, lineType=cv2.LINE_AA)
    return out

def remove_horizontal_connector(gray: np.ndarray, cx_img: float, cy_img: float, r_img: float) -> Tuple[np.ndarray, float]:
    """
    円中心近傍の長い水平線（接続ライン）を検出し、inpaintで除去。
    return: (除去後画像, 検出スコア[0..1]相当)
    """
    g = gray.copy()
    H, W = g.shape[:2]
    y_top = int(max(0, cy_img - 0.18 * r_img))
    y_bot = int(min(H, cy_img + 0.18 * r_img))
    band = g[y_top:y_bot, :]

    edges = cv2.Canny(band, 50, 150)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(0.35 * r_img)), 1))
    edges = cv2.morphologyEx(edges, cv2.MORPH_DILATE, k, iterations=1)

    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=30,
                            minLineLength=int(1.2 * r_img), maxLineGap=10)

    mask = np.zeros_like(band)
    total_len = 0
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0]:
            if abs(y2 - y1) <= 2:
                cv2.line(mask, (x1, y1), (x2, y2), 255, thickness=2)
                total_len += abs(x2 - x1)

    score = min(1.0, total_len / max(1.0, 2.0 * r_img))  # だいたい 0..1
    if mask.sum() == 0:
        return gray, score

    band_inpaint = cv2.inpaint(band, mask, 3, cv2.INPAINT_TELEA)
    out = gray.copy()
    out[y_top:y_bot, :] = band_inpaint
    return out, score

# ---------- ocr ----------
def ocr_with_conf(bw: np.ndarray, lang: str, psm: int, whitelist: Optional[str],
                  keep_spaces: bool, extra_cfg: str) -> Tuple[str, float]:
    cfg = f"--oem 3 --psm {psm}"
    if whitelist:
        cfg += f" -c tessedit_char_whitelist={whitelist} -c load_system_dawg=0 -c load_freq_dawg=0"
    if extra_cfg:
        cfg += " " + extra_cfg
    data = pytesseract.image_to_data(Image.fromarray(bw), lang=lang, config=cfg, output_type=pytesseract.Output.DICT)
    words, confs = [], []
    for t, c in zip(data.get('text', []), data.get('conf', [])):
        t = ("" if t is None else str(t).strip())
        if not t: continue
        words.append(t)
        try:
            ci = float(c)
            if ci >= 0: confs.append(ci)
        except: 
            pass
    text = (" ".join(words) if keep_spaces else "".join(words))
    text = re.sub(r"\s+", " ", text).strip() if keep_spaces else re.sub(r"\s+", "", text)
    return norm(text), (float(np.mean(confs)) if confs else 0.0)

class DebugManager:
    def __init__(self, enable: bool, root: Path):
        self.enable = enable; self.root = root
        if self.enable: self.root.mkdir(parents=True, exist_ok=True)
    def save_img(self, relpath: str, img: Optional[np.ndarray]):
        if not self.enable or img is None: return
        out_path = self.root / relpath
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), img)
    def save_text(self, relpath: str, text: str):
        if not self.enable: return
        out_path = self.root / relpath
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)

def run_ocr_trials(gray: Optional[np.ndarray], lang: str,
                   psms: List[int], whitelist: Optional[str],
                   methods: List[str], dilates: List[int],
                   keep_spaces: bool, dbg: DebugManager, dbg_prefix: str,
                   upsample: float, extra_cfg: str) -> List[Tuple[str, float, np.ndarray, str, int, int]]:
    """ 多候補を生成して返す [(text, conf, bw, method, psm, dilate_k), ...] """
    results = []
    if gray is None: return results
    work = gray
    if upsample and upsample > 1.0:
        work = cv2.resize(work, None, fx=upsample, fy=upsample, interpolation=cv2.INTER_CUBIC)
        dbg.save_img(f"{dbg_prefix}/_upsampled.png", work)
    for dk in dilates:
        for m in methods:
            bw = preprocess(work, m, dk)
            dbg.save_img(f"{dbg_prefix}/bin/{m}_d{dk}.png", bw)
            for psm in psms:
                text, conf = ocr_with_conf(bw, lang, psm, whitelist, keep_spaces, extra_cfg)
                results.append((text, conf, bw, m, psm, dk))
    if results:
        best = max(results, key=lambda x: x[1])
        dbg.save_img(f"{dbg_prefix}/used.png", best[2])
    return results

# ---- bottom normalization & scoring ----
def score_bottom_candidate(raw: str, conf: float) -> Tuple[float, str]:
    s = re.sub(r'[^A-Z0-9]', '', norm(raw.upper()))
    s = rep_common(s)

    # K1 の強制
    if not s.startswith('K'):
        s = 'K' + (s[1:] if len(s) >= 1 else '')
    if len(s) < 2 or s[1] != '1':
        s = 'K1' + (s[2:] if len(s) >= 2 else '')

    # 末尾英字抽出
    tail = ''
    m = re.search(r'[A-Z]$', s)
    if m:
        tail = m.group(0)

    # 数字部分抽出（末尾優先で丸め）
    body = re.sub(r'[^0-9]', '', s[2:])
    if len(body) < 4:
        body = body.rjust(4, '0')
    elif len(body) > 4:
        body = body[-4:]  # ← ここを変更（先頭→末尾優先）

    normalized = '_K1' + body + tail
    #normalized = '_' + s

    # スコア計算（加点バランス調整）
    score = conf
    if len(body) == 4:
        score += 8.0  # ← 4桁一致の加点を強化（6.0 → 8.0）
    if tail:
        score += 8.0  # ← 末尾英字の加点を弱め（12.0 → 8.0）

    return score, normalized

def salvage_tail_letter(gray_region: Optional[np.ndarray], upsample: float) -> Tuple[Optional[str], float]:
    """
    下段の末尾英字を救出。右端18%を切り出し、PSM=10 + [A-Z] で単文字OCR。
    """
    if gray_region is None or gray_region.size == 0:
        return None, 0.0
    g = gray_region
    if upsample and upsample > 1.0:
        g = cv2.resize(g, None, fx=upsample, fy=upsample, interpolation=cv2.INTER_CUBIC)
    H, W = g.shape[:2]
    xa = int(W * 0.82)
    crop = g[:, xa:]
    cands = []
    for m in ("OTSU", "ADAPTIVE"):
        bw = preprocess(crop, m, 0)
        text, conf = ocr_with_conf(
            bw, lang="eng", psm=10, whitelist="ABCDEFGHIJKLMNOPQRSTUVWXYZ",
            keep_spaces=False, extra_cfg=""
        )
        text = re.sub(r"[^A-Z]", "", text)
        if text:
            cands.append((text[-1], conf))
    if not cands:
        return None, 0.0
    letter, conf = max(cands, key=lambda x: x[1])
    return letter, conf

def normalize_desc(s: str) -> str:
    if not s: return s
    t = s
    # 和文の連続文字間スペースを除去
    jap = r"\u3040-\u30FF\u4E00-\u9FFF"
    t = re.sub(fr"(?<=[{jap}])\s+(?=[{jap}])", "", t)
    # よくある誤読の補正
    repl = [
        (r"MP(?:q|g|ac|o|aa)\b", "MPa"),
        (r"\bNor\s*[:：]\s*", "Nor:"),
        (r"m3\s*7/h\b", "m3/h"),
        (r"～|〜", "~"),
        (r"分\s*在\s*型", "分離型"),
        (r"アク\s*リル", "アクリル"),
        (r"\s+", " "),
    ]
    for pat, rep in repl:
        t = re.sub(pat, rep, t)
    # "6 o 2 m" → "6.2m" のような 'o' を小数点に補正
    t = re.sub(r"([0-9])\s*o\s*([0-9])\s*m\b", r"\1.\2m", t)
    # "MP" + 英小文字1～3 を MPa に寄せる（必要に応じて無効化可）
    t = re.sub(r"\bMP[a-z]{1,3}\b", "MPa", t)
    return t.strip()

# ---------- pattern diagnosis & dynamic desc crop ----------
def detect_desc_block(gray: np.ndarray, cx_img: float, cy_img: float, r_img: float,
                      xscale_desc: float, upsample: float,
                      dbg: DebugManager, dbg_prefix: str) -> Tuple[Optional[Tuple[int,int,int,int]], float]:
    """
    円の上側の候補帯から、説明テキスト塊（青枠）を検出して tight 矩形を返す。
    戻り値: (desc_rect or None, detected_height_in_r)
    """
    H, W = gray.shape[:2]
    # 上側候補帯（円の上 0.2r ～ 1.6r、横は ±xscale_desc*r）
    xa = int(max(0, cx_img - xscale_desc * r_img))
    xb = int(min(W, cx_img + xscale_desc * r_img))
    ya = int(max(0, cy_img - 2.60 * r_img)) # 2.60
    yb = int(max(0, cy_img - 1.02 * r_img)) # 1.00
    if ya >= yb or xa >= xb:
        return None, 0.0

    roi = gray[ya:yb, xa:xb]
    dbg.save_img(f"{dbg_prefix}/desc/_roi_top_band.png", roi)

    # 2値化（OTSU→ADAPTIVE の両方で検出して良い方を採用）
    candidates = []
    for method in ("OTSU", "ADAPTIVE"):
        bw = preprocess(roi, method, 1)
        dbg.save_img(f"{dbg_prefix}/desc/_roi_bin_{method}.png", bw)
        # 文字は黒前提（bw=0）。反転して白連結にする
        inv = 255 - bw
        # 小ノイズを除去するオープニング
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
        inv = cv2.morphologyEx(inv, cv2.MORPH_OPEN, k, iterations=1)

        # 連結成分
        num, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
        # 過小/過大を除外して結合（小さすぎる・大きすぎる領域は除外）
        boxes = []
        area_sum = 0
        for i in range(1, num):
            x, y, w, h, a = stats[i]
            if a < 20:     # 微小ノイズ除外
                continue
            if w < 6 or h < 6:  # 細か過ぎるもの除外
                continue
            if w*h > inv.size * 0.5:  # 巨大すぎる領域除外
                continue
            boxes.append((x, y, w, h))
            area_sum += w * h

        if boxes:
            x0 = min(b[0] for b in boxes)
            y0 = min(b[1] for b in boxes)
            x1 = max(b[0]+b[2] for b in boxes)
            y1 = max(b[1]+b[3] for b in boxes)
            rect = (xa + x0, ya + y0, xa + x1, ya + y1)
            candidates.append((rect, area_sum))

    if not candidates:
        return None, 0.0

    # 面積最大のものを採用
    rect, _ = max(candidates, key=lambda t: t[1])
    xa2, ya2, xb2, yb2 = rect
    height_in_r = (yb2 - ya2) / max(1.0, r_img)
    return (xa2, ya2, xb2, yb2), height_in_r

def diagnose_pattern(hline_score: float, desc_h_in_r: float,
                     thresh_hline: float, small_h: float, large_h: float) -> str:
    """
    パターン判定:
      - P2: 水平線あり(>=thresh) かつ 説明高 >= large_h
      - P3: 水平線あり(>=thresh) かつ 説明高 >= small_h
      - P1: それ以外（水平線弱い or 説明が小さい）
    """
    print(desc_h_in_r)
    if hline_score >= thresh_hline:
        if desc_h_in_r >= large_h:
            return "P2"
        if desc_h_in_r >= small_h:
            return "P3"
    return "P1"

# ---------- per item ----------
def ocr_one(img: np.ndarray, item: dict, params: Dict[str, Any], dbg: DebugManager, index: int):
    x0, y0, x1, y1 = item["clip_rect"]; cx, cy = item["center"]; r = item["radius"]
    SCALE = float(params["scale"])
    cx_img = (cx - x0) * SCALE; cy_img = (cy - y0) * SCALE; r_img = r * SCALE
    H, W = img.shape[:2]

    # 1) グレイ化
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 2) 水平接続ラインのみ除去（円は残す）
    gray_no_hline, hline_score = remove_horizontal_connector(gray, cx_img, cy_img, r_img)
    dbg.save_img(f"{index:02d}/_no_hline.png", gray_no_hline)

    # 3) 円を薄消しにする場合はここ（通常OFF）
    # gray_src = draw_ring_kill(gray_no_hline, cx_img, cy_img, r_img, params["ring_width_ratio"], color=128)
    gray_src = gray_no_hline

    # 4) 説明（青枠）の動的検出
    desc_rect_detected, desc_h_in_r = detect_desc_block(
        gray_src, cx_img, cy_img, r_img,
        xscale_desc=params["xscale_desc"], upsample=params["upsample"],
        dbg=dbg, dbg_prefix=f"{index:02d}"
    )

    # 5) パターン診断
    pattern = diagnose_pattern(
        hline_score, desc_h_in_r,
        params["hline_thresh"], params["desc_small_h"], params["desc_large_h"]
    )

    # 6) 可変横幅（赤枠：top/bot）
    xw_top = params["xscale_top"] * r_img
    xw_bot = params["xscale_bot"] * r_img

    # 7) クロップ矩形（赤枠：top/bot）
    th, toff = params["top_band"]
    top_rect = clamp(cx_img - xw_top, cy_img - th*r_img, cx_img + xw_top, cy_img - toff*r_img, W, H)
    bh, boff = params["bot_band"]
    bot_rect = clamp(cx_img - xw_bot, cy_img + boff*r_img, cx_img + xw_bot, cy_img + (boff+bh)*r_img, W, H)

    # 8) 説明（青枠：動的）／失敗時は従来 fallback（ページ上部）
    if desc_rect_detected is not None:
        desc_rect = clamp(*desc_rect_detected, W, H)
    else:
        desc_rect = clamp(0, 0, W, int(cy_img - params["desc_edge"]*r_img), W, H)

    def crop(src: np.ndarray, rect):
        if rect is None or src is None: return None
        xa, ya, xb, yb = map(int, rect)
        return src[ya:yb, xa:xb]

    top_img  = crop(gray_src, top_rect);   dbg.save_img(f"{index:02d}/top/_crop.png", top_img)
    bot_img_after_line_removal = crop(gray_src, bot_rect); dbg.save_img(f"{index:02d}/bot/_crop_no_hline.png", bot_img_after_line_removal)
    desc_img = crop(gray_src, desc_rect);  dbg.save_img(f"{index:02d}/desc/_crop_detected.png", desc_img)

    # パターン・数値ログ
    dbg.save_text(f"{index:02d}/_pattern.txt", f"pattern={pattern}\nhline_score={hline_score:.3f}\ndesc_h_in_r={desc_h_in_r:.3f}")

    # extra_cfg 準備（user-words/patterns）
    extra_cfg_parts = []
    if params.get("user_words"):    extra_cfg_parts.append(f"--user-words {params['user_words']}")
    if params.get("user_patterns"): extra_cfg_parts.append(f"--user-patterns {params['user_patterns']}")
    extra_cfg = " ".join(extra_cfg_parts)

    # --- TOP: 多候補から conf 最大を採用 ---
    top_trials = run_ocr_trials(
        top_img, params["lang_tag"], [params["psm_tag_primary"], params["psm_tag_fallback"]],
        params["whitelist_top"], ["OTSU", "ADAPTIVE"], [params["dilate_top"]],
        False, dbg, f"{index:02d}/top", params["upsample"], extra_cfg
    )
    top_text, top_conf = ("", 0.0) if not top_trials else max(top_trials, key=lambda x: x[1])[:2]
    top = best_top(top_text)

    # --- BOT: 候補プール → スコア最大を採用 ---
    bot_trials = run_ocr_trials(
        bot_img_after_line_removal, params["lang_tag"],
        [params["psm_bot_primary"], params["psm_bot_fallback"], 7, 6],
        params["whitelist_bot"], ["OTSU", "ADAPTIVE"], [0, 1, 2],
        False, dbg, f"{index:02d}/bot", params["upsample"], extra_cfg
    )
    best_score, best_bot, bot_meta = -1e9, "K10000", {}
    for (raw, conf, bw, m, psm, dk) in bot_trials:
        sc, normed = score_bottom_candidate(raw, conf)
        if sc > best_score:
            best_score, best_bot = sc, normed
            bot_meta = {"conf": conf, "method": m, "psm": psm, "dilate": dk}
    bottom = best_bot

    # 末尾英字が無ければテール・サルベージを実施
    if not re.search(r'[A-Z]$', bottom):
        tail, tconf = salvage_tail_letter(bot_img_after_line_removal, params["upsample"])
        if tail and tconf >= 60.0:
            bottom = bottom + tail
            bot_meta["tail_salvaged"] = {"letter": tail, "conf": tconf}

    # --- DESC: 多候補から conf 最大 → 正規化 ---
    desc_trials = run_ocr_trials(
        desc_img, params["lang_desc"], [params["psm_desc"]],
        None, ["OTSU", "ADAPTIVE"], [params["dilate_desc"]],
        True, dbg, f"{index:02d}/desc", params["upsample"], extra_cfg
    )
    desc_text, desc_conf = ("", 0.0) if not desc_trials else max(desc_trials, key=lambda x: x[1])[:2]
    desc = normalize_desc(desc_text)

    tag = top + bottom
    conf = {
        "pattern": pattern,
        "top": {"conf": top_conf},
        "bot": {"conf": bot_meta.get("conf", 0.0), "method": bot_meta.get("method"),
                "psm": bot_meta.get("psm"), "dilate": bot_meta.get("dilate"),
                **({"tail_salvaged": bot_meta["tail_salvaged"]} if "tail_salvaged" in bot_meta else {})},
        "desc": {"conf": desc_conf},
    }
    return tag, desc, conf

# ---------- CLI ----------
def parse_band(s: str) -> Tuple[float, float]:
    a, b = s.split(",")
    return (float(a), float(b))

def build_argparser():
    p = argparse.ArgumentParser(description="OCR v7.3 with pattern diagnosis, dynamic desc crop, horizontal-line removal, tail salvage, and strong bottom scoring.")
    p.add_argument("--zip", default="roi_crops_centered_v2.zip")
    p.add_argument("--meta", default="roi_crops_centered_v2_meta.json")
    p.add_argument("--out", default="output_with_text_ocr_v7.json")
    p.add_argument("--extract-dir", default="cropped_images_v7")

    p.add_argument("--scale", type=float, default=2.0)
    p.add_argument("--ring-width-ratio", type=float, default=0.00)  # 既定: 円は消さない
    # 可変BAND/横幅（赤枠：top/bot）
    p.add_argument("--top-band", type=parse_band, default="0.80,0.10")
    p.add_argument("--bot-band", type=parse_band, default="0.75,0.10")
    p.add_argument("--desc-edge", type=float, default=1.05)   # Fallback 用
    p.add_argument("--xscale-top", type=float, default=0.90)
    p.add_argument("--xscale-bot", type=float, default=1.12)  # 末尾英字保護
    # 説明（青枠）の検出用
    p.add_argument("--xscale-desc", type=float, default=1.50) # 円中心 ± xscale_desc*r を候補横幅に
    p.add_argument("--hline-thresh", type=float, default=0.30)
    p.add_argument("--desc-small-h", type=float, default=0.80)  # r 比：小さめ（~2行）0.40
    p.add_argument("--desc-large-h", type=float, default=1.20)  # r 比：大きめ（3行以上目安）0.90

    # 領域別 dilate
    p.add_argument("--dilate-top", type=int, default=1)
    p.add_argument("--dilate-bot", type=int, default=0)       # 細字保護
    p.add_argument("--dilate-desc", type=int, default=1)
    # PSM/LANG
    p.add_argument("--psm-tag-primary", type=int, default=7)
    p.add_argument("--psm-tag-fallback", type=int, default=13)
    p.add_argument("--psm-bot-primary", type=int, default=8)
    p.add_argument("--psm-bot-fallback", type=int, default=13)
    p.add_argument("--psm-desc", type=int, default=6)
    p.add_argument("--lang-tag", default="eng")
    p.add_argument("--lang-desc", default="jpn+eng")
    p.add_argument("--whitelist-top", default="1LIAFPI")
    p.add_argument("--whitelist-bot", default="K0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    # 処理全般
    p.add_argument("--upsample", type=float, default=2.6)      # 微細記号強化
    p.add_argument("--debug", action="store_true")
    p.add_argument("--debug-dir", default="debug_v7")
    p.add_argument("--emit-conf", action="store_true")
    p.add_argument("--tesseract-cmd", default=None)
    p.add_argument("--tessdata-dir", default=None)
    p.add_argument("--user-words", default=None)
    p.add_argument("--user-patterns", default=None)
    return p

def main():
    ap = build_argparser()
    args = ap.parse_args()
    if args.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = args.tesseract_cmd
    if args.tessdata_dir:
        os.environ["TESSDATA_PREFIX"] = args.tessdata_dir

    params: Dict[str, Any] = {
        "scale": args.scale, "ring_width_ratio": args.ring_width_ratio,
        "top_band": args.top_band, "bot_band": args.bot_band, "desc_edge": args.desc_edge,
        "xscale_top": args.xscale_top, "xscale_bot": args.xscale_bot,
        "xscale_desc": args.xscale_desc,
        "hline_thresh": args.hline_thresh,
        "desc_small_h": args.desc_small_h, "desc_large_h": args.desc_large_h,
        "dilate_top": args.dilate_top, "dilate_bot": args.dilate_bot, "dilate_desc": args.dilate_desc,
        "psm_tag_primary": args.psm_tag_primary, "psm_tag_fallback": args.psm_tag_fallback,
        "psm_bot_primary": args.psm_bot_primary, "psm_bot_fallback": args.psm_bot_fallback,
        "psm_desc": args.psm_desc, "lang_tag": args.lang_tag, "lang_desc": args.lang_desc,
        "whitelist_top": args.whitelist_top, "whitelist_bot": args.whitelist_bot,
        "upsample": args.upsample, "user_words": args.user_words, "user_patterns": args.user_patterns,
    }

    extract_dir = Path(args.extract_dir); extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip, "r") as z: z.extractall(str(extract_dir))
    with open(args.meta, "r", encoding="utf-8") as f: meta = json.load(f)

    dbg = DebugManager(enable=bool(args.debug), root=Path(args.debug_dir))
    out = [{"width": PAGE_W, "height": PAGE_H}]

    for i, item in enumerate(meta["items"], start=1):
        img = cv2.imread(str(extract_dir / f"circle_{i:02d}.png"))
        if img is None:
            out.append({"center": item["center"], "radius": item["radius"], "tag": "", "description": ""})
            print(f"[{i:02d}] (missing)")
            continue

        tag, desc, conf = ocr_one(img, item, params, dbg, i)
        rec = {"center": item["center"], "radius": item["radius"], "tag": tag, "description": desc}
        if args.emit_conf: rec["conf"] = conf
        out.append(rec)
        print(f"[{i:02d}] tag='{tag}' desc='{(desc[:60] + '...') if len(desc) > 60 else desc}'")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
