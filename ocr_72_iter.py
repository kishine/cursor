# -*- coding: utf-8 -*-
"""
ocr_7_iter.py

- bot 横幅を可変 (--xscale-bot)、top も別指定可 (--xscale-top)
- dilate を領域別に (--dilate-top/--dilate-bot/--dilate-desc)
- bot: 複数候補のプール & スコアリングで末尾英字・4桁一致を優先
- desc: 正規化ルールを拡充（和文スペース除去/MPa周辺/Nor:/m3/h/分離型/アクリル）
- upsample 既定 2.2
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
    g = cv2.bilateralFilter(gray, 7, 35, 35)
    if method == "ADAPTIVE":
        bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 31, 10)
    else:
        _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if dilate_k and dilate_k > 0:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (dilate_k, dilate_k))
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k)
    if (bw == 0).sum() / bw.size < 0.2:
        bw = 255 - bw
    return bw

def draw_ring_kill(gray: np.ndarray, cx_img: float, cy_img: float, r_img: float, ring_width_ratio: float) -> np.ndarray:
    out = gray.copy()
    t = int(max(3, min(18, ring_width_ratio * r_img)))
    cv2.circle(out, (int(cx_img), int(cy_img)), int(r_img), color=255, thickness=t, lineType=cv2.LINE_AA)
    return out

import numpy as np, cv2

def remove_horizontal_connector(gray: np.ndarray, cx: float, cy: float, r: float) -> np.ndarray:
    """円内の長い水平線（接続ライン）を検出し inpaint で除去"""
    g = gray.copy()
    H, W = g.shape[:2]
    # 中心近傍の帯だけ観察（計算量と誤検出を抑制）
    yh = int(max(0, cy - 0.18 * r))
    yl = int(min(H, cy + 0.18 * r))
    band = g[yh:yl, :]  # バンド

    # エッジ→確実な線検出
    edges = cv2.Canny(band, 50, 150)
    # 横長の線を強調（形態学）
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (int(0.35 * r), 1))
    edges = cv2.morphologyEx(edges, cv2.MORPH_DILATE, k, iterations=1)

    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=30,
                            minLineLength=int(1.2 * r), maxLineGap=10)

    mask = np.zeros_like(band)
    if lines is not None:
        for x1, y1, x2, y2 in lines[:,0]:
            # ほぼ水平のみ採用
            if abs(y2 - y1) <= 2:
                cv2.line(mask, (x1, y1), (x2, y2), 255, thickness=2)

    if mask.sum() == 0:
        return gray  # 見つからない場合は原画像

    # Inpaint（TELEA）で線を埋める
    band_inpaint = cv2.inpaint(band, mask, 3, cv2.INPAINT_TELEA)
    out = gray.copy()
    out[yh:yl, :] = band_inpaint
    return out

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
        except: pass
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

def run_ocr_trials(gray: Optional[np.ndarray], lang: str,
                   psms: List[int], whitelist: Optional[str],
                   methods: List[str], dilates: List[int],
                   keep_spaces: bool, dbg: DebugManager, dbg_prefix: str,
                   upsample: float, extra_cfg: str) -> List[Tuple[str, float, np.ndarray, str, int, int]]:
    """ 多候補を生成して返す [(text, conf, bw, method, psm, dilate_k), ...] """
    results = []
    if gray is None: return results
    if upsample and upsample > 1.0:
        gray = cv2.resize(gray, None, fx=upsample, fy=upsample, interpolation=cv2.INTER_CUBIC)
        dbg.save_img(f"{dbg_prefix}/_upsampled.png", gray)
    for dk in dilates:
        for m in methods:
            bw = preprocess(gray, m, dk)
            dbg.save_img(f"{dbg_prefix}/bin/{m}_d{dk}.png", bw)
            for psm in psms:
                text, conf = ocr_with_conf(bw, lang, psm, whitelist, keep_spaces, extra_cfg)
                results.append((text, conf, bw, m, psm, dk))
    # 代表として conf 最大の used を保存
    if results:
        best = max(results, key=lambda x: x[1])
        dbg.save_img(f"{dbg_prefix}/used.png", best[2])
    return results

# ---- domain-specific: bottom normalization & scoring ----
def score_bottom_candidate(raw: str, conf: float) -> Tuple[float, str]:
    """ 候補テキストにスコア付与し、正規化後の bottom を返す """
    s = re.sub(r'[^A-Z0-9]', '', norm(raw.upper()))
    s = rep_common(s)
    # K1 の強制
    if not s.startswith('K'): s = 'K' + s[1:] if len(s) >= 1 else 'K'
    if len(s) < 2 or s[1] != '1': s = 'K1' + (s[2:] if len(s) >= 2 else '')
    # 抽出
    tail = ''
    m = re.search(r'[A-Z]$', s)
    if m: tail = m.group(0)
    body = re.sub(r'[^0-9]', '', s[2:])
    # 桁補正
    if len(body) < 4:
        body = body.rjust(4, '0')
    elif len(body) > 4:
        body = body[:4]
    normalized = 'K1' + body + tail
    # スコア: conf + パターン適合
    score = conf
    if tail: score += 8.0         # 末尾英字ありを強めに優先
    if len(body) == 4: score += 4.0
    return score, normalized

def normalize_desc(s: str) -> str:
    if not s: return s
    t = s
    # 和文の連続文字間スペースを除去
    jap = r"\u3040-\u30FF\u4E00-\u9FFF"
    t = re.sub(fr"(?<=[{jap}])\s+(?=[{jap}])", "", t)
    # よくある誤読の補正
    repl = [
        (r"MP(?:q|g|ac|o|aa)\b", "MPa"),
        (r"\bNo\s*[:：]\s*", "Nor:"),
        (r"m3\s*7h\b", "m3/h"),
        (r"～|〜", "~"),
        (r"分\s*在\s*型", "分離型"),
        (r"アク\s*リル", "アクリル"),
        (r"\s+", " "),
    ]
    for pat, rep in repl:
        t = re.sub(pat, rep, t)
    return t.strip()

import numpy as np
import cv2

def remove_horizontal_connector(gray: np.ndarray, cx_img: float, cy_img: float, r_img: float) -> np.ndarray:
    """
    円内の長い水平線（接続ライン）を検出し inpaint で除去する
    gray    : グレイスケール画像（ページ or ROI）
    cx_img  : 円中心 x（画像座標）
    cy_img  : 円中心 y（画像座標）
    r_img   : 円半径（画像座標）
    """
    g = gray.copy()
    H, W = g.shape[:2]

    # 中心近傍の帯だけ観察（誤検出抑制＆高速化）
    y_top = int(max(0, cy_img - 0.18 * r_img))
    y_bot = int(min(H, cy_img + 0.18 * r_img))
    band = g[y_top:y_bot, :]

    # エッジ → 横長の線を強調
    edges = cv2.Canny(band, 50, 150)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(0.35 * r_img)), 1))
    edges = cv2.morphologyEx(edges, cv2.MORPH_DILATE, k, iterations=1)

    # HoughLinesP で水平線抽出
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=30,
                            minLineLength=int(1.2 * r_img), maxLineGap=10)

    # マスク生成
    mask = np.zeros_like(band)
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0]:
            if abs(y2 - y1) <= 2:  # ほぼ水平のみ
                cv2.line(mask, (x1, y1), (x2, y2), 255, thickness=2)

    # 何も検出できなければそのまま返す
    if mask.sum() == 0:
        return gray

    # Inpaint（TELEA）で線を埋め戻す
    band_inpaint = cv2.inpaint(band, mask, 3, cv2.INPAINT_TELEA)
    out = gray.copy()
    out[y_top:y_bot, :] = band_inpaint
    return out

# ---------- per item ----------
def ocr_one(img: np.ndarray, item: dict, params: dict, dbg: DebugManager, index: int):
    # --- 既存座標計算 ---
    x0, y0, x1, y1 = item["clip_rect"]
    cx, cy = item["center"]
    r  = item["radius"]
    SCALE = float(params["scale"])
    cx_img = (cx - x0) * SCALE
    cy_img = (cy - y0) * SCALE
    r_img  = r * SCALE

    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # --- (A) 水平ライン除去（円は消さない）---
    gray_no_hline = remove_horizontal_connector(gray, cx_img, cy_img, r_img)
    dbg.save_img(f"{index:02d}/_no_hline.png", gray_no_hline)

    # ※もしリング薄消しも使いたい場合はここでオプション:
    # gray_src = draw_ring_kill(gray_no_hline, cx_img, cy_img, r_img, params["ring_width_ratio"])  # color=128の薄消し版にしてもOK
    gray_src = gray_no_hline  # 基本はこれでOK

    # --- (B) クロップ矩形 ---
    xw_top = params.get("xscale_top", 0.90) * r_img
    xw_bot = params.get("xscale_bot", 1.05) * r_img

    th, toff = params["top_band"]
    top_rect = clamp(cx_img - xw_top, cy_img - th*r_img, cx_img + xw_top, cy_img - toff*r_img, W, H)

    bh, boff = params["bot_band"]
    bot_rect = clamp(cx_img - xw_bot, cy_img + boff*r_img, cx_img + xw_bot, cy_img + (boff + bh)*r_img, W, H)

    desc_rect = clamp(0, 0, W, int(cy_img - params["desc_edge"]*r_img), W, H)

    # --- (C) クロップ関数（srcを引数化）---
    def crop(src: np.ndarray, rect):
        if rect is None or src is None:
            return None
        xa, ya, xb, yb = map(int, rect)
        return src[ya:yb, xa:xb]

    # --- (D) ここで定義します ---
    top_img  = crop(gray_src, top_rect)
    bot_img_after_line_removal  = crop(gray_src, bot_rect)   # ← 定義（これが質問の変数）
    desc_img = crop(gray_src, desc_rect)
    #top_img  = crop(top_rect);  dbg.save_img(f"{index:02d}/top/_crop.png", top_img)
    bot_img  = crop(bot_rect);  dbg.save_img(f"{index:02d}/bot/_crop.png", bot_img)
    #desc_img = crop(desc_rect); dbg.save_img(f"{index:02d}/desc/_crop.png", desc_img)


    # デバッグ保存（任意）
    dbg.save_img(f"{index:02d}/top/_crop.png", top_img)
    dbg.save_img(f"{index:02d}/bot/_crop_no_hline.png", bot_img_after_line_removal)
    dbg.save_img(f"{index:02d}/desc/_crop.png", desc_img)

    extra_cfg = []
    if params.get("user_words"):    extra_cfg.append(f"--user-words {params['user_words']}")
    if params.get("user_patterns"): extra_cfg.append(f"--user-patterns {params['user_patterns']}")
    extra_cfg = " ".join(extra_cfg)

    # --- (E) 以降の OCR 入力として使う ---
    # top: 単一候補最良
    top_trials = run_ocr_trials(
        top_img, params["lang_tag"], [params["psm_tag_primary"], params["psm_tag_fallback"]],
        params["whitelist_top"], ["OTSU", "ADAPTIVE"], [params["dilate_top"]],
        False, dbg, f"{index:02d}/top", params["upsample"], extra_cfg
    )
    top_text, top_conf = ("", 0.0) if not top_trials else max(top_trials, key=lambda x: x[1])[:2]
    top = best_top(top_text)

    # 例：bot の候補探索
    bot_trials = run_ocr_trials(
        bot_img_after_line_removal,          # ← ここに渡す
        params["lang_tag"],
        [params["psm_bot_primary"], params["psm_bot_fallback"], 7, 6],
        params["whitelist_bot"],
        ["OTSU", "ADAPTIVE"],
        [0, 1, 2],
        False, dbg, f"{index:02d}/bot", params["upsample"], extra_cfg=""
    )

    # （中略：スコアリング→best_bot 決定など）
    top_text, top_conf = ("", 0.0) if not top_trials else max(top_trials, key=lambda x: x[1])[:2]
    top = best_top(top_text)

    # bot: 候補プール → スコア最大を採用
    bot_trials = run_ocr_trials(
        bot_img, params["lang_tag"], [params["psm_bot_primary"], params["psm_bot_fallback"], 7],
        params["whitelist_bot"], ["OTSU", "ADAPTIVE"], [0, params["dilate_bot"]],
        False, dbg, f"{index:02d}/bot", params["upsample"], extra_cfg
    )
    best_score, best_bot, bot_meta = -1e9, "K10000", {}
    for (raw, conf, bw, m, psm, dk) in bot_trials:
        sc, normed = score_bottom_candidate(raw, conf)
        if sc > best_score:
            best_score, best_bot = sc, normed
            bot_meta = {"conf": conf, "method": m, "psm": psm, "dilate": dk}
    bottom = best_bot

    # --- (F) 末尾英字が無ければ“テール・サルベージ” ---
    if not re.search(r'[A-Z]$', best_bot):
        tail, tconf = salvage_tail_letter(bot_img_after_line_removal, params["upsample"])
        if tail and tconf >= 60.0:
            best_bot = best_bot + tail
    # desc
    desc_trials = run_ocr_trials(
        desc_img, params["lang_desc"], [params["psm_desc"]],
        None, ["OTSU", "ADAPTIVE"], [params["dilate_desc"]],
        True, dbg, f"{index:02d}/desc", params["upsample"], extra_cfg
    )
    desc_text, desc_conf = ("", 0.0) if not desc_trials else max(desc_trials, key=lambda x: x[1])[:2]
    desc = normalize_desc(desc_text)

    tag = top + bottom
    conf = {
        "top": {"conf": top_conf},
        "bot": {"conf": bot_meta.get("conf", 0.0), "method": bot_meta.get("method"), "psm": bot_meta.get("psm"), "dilate": bot_meta.get("dilate")},
        "desc": {"conf": desc_conf},
    }
    return tag, desc, conf

def salvage_tail_letter(gray_region: np.ndarray, upsample: float) -> tuple[str|None, float]:
    if gray_region is None or gray_region.size == 0:
        return None, 0.0
    g = gray_region
    if upsample and upsample > 1.0:
        g = cv2.resize(g, None, fx=upsample, fy=upsample, interpolation=cv2.INTER_CUBIC)
    H, W = g.shape[:2]
    xa = int(W * 0.82)  # 右端 18%
    crop = g[:, xa:]
    best, best_conf = None, 0.0
    for method in ("OTSU", "ADAPTIVE"):
        bw = preprocess(crop, method, 0)
        text, conf = ocr_with_conf(
            bw, lang="eng", psm=10,
            whitelist="ABCDEFGHIJKLMNOPQRSTUVWXYZ",
            keep_spaces=False, extra_cfg=""
        )
        cand = re.sub(r"[^A-Z]", "", text)
        if cand:
            if conf > best_conf:
                best, best_conf = cand[-1], conf
    return best, best_conf

# ---------- CLI ----------
def parse_band(s: str) -> Tuple[float, float]:
    a, b = s.split(",")
    return (float(a), float(b))

def build_argparser():
    p = argparse.ArgumentParser(description="OCR v7 with wider bottom crop, per-region dilate, candidate pooling, and stronger normalization.")
    p.add_argument("--zip", default="roi_crops_centered_v2.zip")
    p.add_argument("--meta", default="roi_crops_centered_v2_meta.json")
    p.add_argument("--out", default="output_with_text_ocr_v7.json")
    p.add_argument("--extract-dir", default="cropped_images_v7")

    p.add_argument("--scale", type=float, default=2.0)
    p.add_argument("--ring-width-ratio", type=float, default=0.06)

    # 可変BAND/横幅
    p.add_argument("--top-band", type=parse_band, default="0.70,0.10")
    p.add_argument("--bot-band", type=parse_band, default="0.75,0.10")
    p.add_argument("--desc-edge", type=float, default=1.05)
    p.add_argument("--xscale-top", type=float, default=0.90)
    p.add_argument("--xscale-bot", type=float, default=1.05)  # ← 末尾英字保護

    # 領域別 dilate
    p.add_argument("--dilate-top", type=int, default=1)
    p.add_argument("--dilate-bot", type=int, default=0)       # ← 細字保護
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

    p.add_argument("--upsample", type=float, default=2.2)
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

    params = {
        "scale": args.scale, "ring_width_ratio": args.ring_width_ratio,
        "top_band": args.top_band, "bot_band": args.bot_band, "desc_edge": args.desc_edge,
        "xscale_top": args.xscale_top, "xscale_bot": args.xscale_bot,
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
            print(f"[{i:02d}] (missing)"); continue
        tag, desc, conf = ocr_one(img, item, params, dbg, i)
        rec = {"center": item["center"], "radius": item["radius"], "tag": tag, "description": desc}
        if args.emit_conf: rec["conf"] = conf
        out.append(rec)
        print(f"[{i:02d}] tag='{tag}' desc='{(desc[:60] + '...') if len(desc) > 60 else desc}'")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
