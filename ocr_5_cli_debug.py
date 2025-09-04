# -*- coding: utf-8 -*-
"""
ocr_5_cli_debug.py

改訂点:
- CLI (argparse) 化: ZIP/JSON/出力/PSM/BAND/リング幅/スケール/DILATE/言語 等を引数指定
- デバッグ出力: 各領域のクロップ & 二値画像 (OTSU/ADAPTIVE)、採用画像(used) を保存
- confidence 取得: image_to_data の conf を平均化し、低信頼のみフォールバック強化
"""

import os, re, json, zipfile, unicodedata, argparse, shutil
from pathlib import Path
from typing import Tuple, Optional, Dict, Any, List
import numpy as np
import cv2
from PIL import Image
import pytesseract

# -----------------------------
# 既定値（デフォルト）
# -----------------------------
DEFAULT_ZIP = "roi_crops_centered_v2.zip"
DEFAULT_META = "roi_crops_centered_v2_meta.json"
DEFAULT_OUT_JSON = "output_with_text_ocr_v5.json"
DEFAULT_EXTRACT_DIR = "cropped_images_v5"

PAGE_W, PAGE_H = 2384.0, 1684.0

TOP_CHOICES = ["1LIA", "1PI", "1FI"]  # 上段はこの3種に強制マッピング
LANG_TAG_DEFAULT = "eng"              # 英数字のみ
LANG_DESC_DEFAULT = "jpn+eng"

PSM_TAG_PRIMARY_DEFAULT = 7   # 単一行
PSM_TAG_FALLBACK_DEFAULT = 13 # raw line
PSM_DESC_DEFAULT = 6          # 段落

WHITELIST_TOP_DEFAULT = "1LIAFPI"
WHITELIST_BOT_DEFAULT = "K0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

BIN_METHODS_ORDER_DEFAULT = ["OTSU", "ADAPTIVE"]  # 順に試行
DILATE_K_DEFAULT = 1
RING_WIDTH_RATIO_DEFAULT = 0.06  # 円リングの消去太さ (3〜18pxにクリップ)
TOP_BAND_DEFAULT = (0.70, 0.10)  # [cy-0.70r, cy-0.10r]
BOT_BAND_DEFAULT = (0.75, 0.10)  # [cy+0.10r, cy+0.85r]
DESC_EDGE_DEFAULT = 1.05         # description 下端 y = cy - 1.05*r
SCALE_DEFAULT = 2.0              # 2xレンダ前提

MIN_CONF_DEFAULT = 65            # 早期確定の最低信頼度基準（0-100）
MIN_CONF_DESC_DEFAULT = 55       # description は少し緩め

# -----------------------------
# ユーティリティ
# -----------------------------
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
        if s[0] in {'I', 'l', '|'}:
            s = '1' + s[1:]
        else:
            s = '1' + s
    cand = min(TOP_CHOICES, key=lambda t: edit_distance(s, t))
    return cand

def fix_bottom(s: str) -> str:
    s = re.sub(r'[^A-Z0-9]', '', norm(s.upper()))
    s = rep_common(s)
    if not s.startswith('K'):
        s = 'K' + (s[1:] if len(s) >= 1 else '')
        if not s: s = 'K'
    if len(s) < 2 or s[1] != '1':
        s = 'K1' + (s[2:] if len(s) >= 2 else '')
        if len(s) < 2: s = 'K1'
    body = re.sub(r'[^0-9]', '', s[2:])  # 'K1' の後ろ
    tail = ''
    m = re.search(r'[A-Z]$', s)
    if m: tail = m.group(0)
    if len(body) < 3:
        body = body.ljust(3, '0')
    return 'K1' + body + tail

def clamp(xa, ya, xb, yb, W, H):
    xa, xb = int(max(0, xa)), int(min(W, xb))
    ya, yb = int(max(0, ya)), int(min(H, yb))
    return None if xb <= xa or yb <= ya else (xa, ya, xb, yb)

# -----------------------------
# 画像前処理・リング除去
# -----------------------------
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
    # 黒文字を前提、黒が少なければ反転
    if (bw == 0).sum() / bw.size < 0.2:
        bw = 255 - bw
    return bw

def draw_ring_kill(gray: np.ndarray,
                   cx_img: float, cy_img: float, r_img: float,
                   ring_width_ratio: float) -> np.ndarray:
    out = gray.copy()
    t = int(max(3, min(18, ring_width_ratio * r_img)))
    cv2.circle(out, (int(cx_img), int(cy_img)), int(r_img),
               color=255, thickness=t, lineType=cv2.LINE_AA)
    return out

# -----------------------------
# OCR（confidence付き）
# -----------------------------
def ocr_with_conf(bw: np.ndarray,
                  lang: str,
                  psm: int,
                  whitelist: Optional[str] = None,
                  keep_spaces: bool = False) -> Tuple[str, float]:
    cfg = f"--oem 3 --psm {psm}"
    if whitelist:
        cfg += f" -c tessedit_char_whitelist={whitelist} -c load_system_dawg=0 -c load_freq_dawg=0"
    # image_to_data で単語ごとの conf を取得
    data = pytesseract.image_to_data(Image.fromarray(bw), lang=lang, config=cfg, output_type=pytesseract.Output.DICT)
    words = []
    confs = []
    for t, c in zip(data.get('text', []), data.get('conf', [])):
        if t is None: 
            continue
        t = str(t).strip()
        if t == '':
            continue
        words.append(t)
        try:
            ci = float(c)
            if ci >= 0:
                confs.append(ci)
        except Exception:
            pass
    # テキストの組み立て
    if keep_spaces:
        text = " ".join(words)
        text = re.sub(r"[\t\r\n]+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
    else:
        text = "".join(words)
        text = re.sub(r"\s+", "", text)
    conf = float(np.mean(confs)) if confs else 0.0
    return norm(text), conf

# -----------------------------
# デバッグ保存
# -----------------------------
class DebugManager:
    def __init__(self, enable: bool, root: Path):
        self.enable = enable
        self.root = root
        if self.enable:
            if self.root.exists():
                # 毎回クリアしたい場合はここで削除
                # shutil.rmtree(self.root)
                self.root.mkdir(parents=True, exist_ok=True)
            else:
                self.root.mkdir(parents=True, exist_ok=True)

    def save_img(self, relpath: str, img: np.ndarray):
        if not self.enable or img is None:
            return
        out_path = self.root / relpath
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), img)

# -----------------------------
# OCR 実行 with フォールバック制御
# -----------------------------
def run_ocr_strategy(gray_region: np.ndarray,
                     lang: str,
                     psm_primary: int,
                     psm_fallback: int,
                     whitelist: Optional[str],
                     bin_methods: List[str],
                     dilate_k: int,
                     min_conf: float,
                     keep_spaces: bool,
                     dbg: DebugManager,
                     dbg_prefix: str) -> Tuple[str, float, np.ndarray, str, int]:
    """
    戻り値: (text, conf, used_bw, used_method, used_psm)
    - primary {OTSU, psm_primary} を最初に試し、十分な信頼度なら即採用
    - 不足時のみ fallback（psm 変更/ADAPTIVE）を試行
    - 最終的には conf 最大の結果を採用
    """
    if gray_region is None:
        return "", 0.0, None, "", -1

    best = {"text": "", "conf": -1.0, "bw": None, "method": "", "psm": -1}

    # 全 binarization を生成して保存（デバッグ用）
    bins = {}
    for m in bin_methods:
        bw = preprocess(gray_region, m, dilate_k)
        bins[m] = bw
        dbg.save_img(f"{dbg_prefix}/bin/{m}.png", bw)

    # 試行順
    trials = []
    # 1) primary method: bin_methods[0], PSM primary
    trials.append((bin_methods[0], psm_primary))
    # 2) primary method: PSM fallback
    trials.append((bin_methods[0], psm_fallback))
    # 3) secondary method: PSM primary
    if len(bin_methods) > 1:
        trials.append((bin_methods[1], psm_primary))
        # 4) secondary method: PSM fallback
        trials.append((bin_methods[1], psm_fallback))

    # 実行
    for idx, (method, psm) in enumerate(trials, 1):
        bw = bins[method]
        text, conf = ocr_with_conf(bw, lang, psm, whitelist, keep_spaces)
        # 初回結果が十分なら早期確定
        if idx == 1:
            best = {"text": text, "conf": conf, "bw": bw, "method": method, "psm": psm}
            # 文字が含まれ、かつ信頼度が閾値以上なら確定
            if re.search(r"[A-Za-z0-9]", text) and conf >= min_conf:
                dbg.save_img(f"{dbg_prefix}/used.png", bw)
                return text, conf, bw, method, psm
            # 以降はより高 conf を探す
            continue

        # ベスト更新
        if conf > best["conf"]:
            best = {"text": text, "conf": conf, "bw": bw, "method": method, "psm": psm}

    # 最良を採用（conf が低い/空でも、ここで確定）
    if best["bw"] is not None:
        dbg.save_img(f"{dbg_prefix}/used.png", best["bw"])
    return best["text"], best["conf"], best["bw"], best["method"], best["psm"]

# -----------------------------
# 1アイテム OCR
# -----------------------------
def ocr_one(img: np.ndarray,
            item: dict,
            params: Dict[str, Any],
            dbg: DebugManager,
            index: int) -> Tuple[str, str]:
    x0, y0, x1, y1 = item["clip_rect"]
    cx, cy = item["center"]
    r = item["radius"]

    SCALE = float(params["scale"])
    cx_img = (cx - x0) * SCALE
    cy_img = (cy - y0) * SCALE
    r_img = r * SCALE
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # リング消去
    no_ring = draw_ring_kill(
        gray, cx_img, cy_img, r_img, params["ring_width_ratio"]
    )
    dbg.save_img(f"{index:02d}/_ring_killed.png", no_ring)

    # クロップ矩形の算出
    th, toff = params["top_band"]
    top_rect = clamp(cx_img - 0.9*r_img, cy_img - th*r_img,
                     cx_img + 0.9*r_img, cy_img - toff*r_img, W, H)
    bh, boff = params["bot_band"]
    bot_rect = clamp(cx_img - 0.9*r_img, cy_img + boff*r_img,
                     cx_img + 0.9*r_img, cy_img + (boff+bh)*r_img, W, H)
    desc_rect = clamp(0, 0, W, int(cy_img - params["desc_edge"]*r_img), W, H)

    def crop(rect):
        if rect is None: 
            return None
        xa, ya, xb, yb = rect
        return no_ring[ya:yb, xa:xb]

    # 領域クロップ保存
    top_img  = crop(top_rect);  dbg.save_img(f"{index:02d}/top/_crop.png", top_img)
    bot_img  = crop(bot_rect);  dbg.save_img(f"{index:02d}/bot/_crop.png", bot_img)
    desc_img = crop(desc_rect); dbg.save_img(f"{index:02d}/desc/_crop.png", desc_img)

    # OCR 上段
    top_raw, top_conf, _, _, _ = run_ocr_strategy(
        top_img, params["lang_tag"], params["psm_tag_primary"], params["psm_tag_fallback"],
        params["whitelist_top"], params["bin_methods"], params["dilate_k"], params["min_conf"],
        keep_spaces=False, dbg=dbg, dbg_prefix=f"{index:02d}/top"
    )
    top = best_top(top_raw)

    # OCR 下段
    bot_raw, bot_conf, _, _, _ = run_ocr_strategy(
        bot_img, params["lang_tag"], params["psm_tag_primary"], params["psm_tag_fallback"],
        params["whitelist_bot"], params["bin_methods"], params["dilate_k"], params["min_conf"],
        keep_spaces=False, dbg=dbg, dbg_prefix=f"{index:02d}/bot"
    )
    bottom = fix_bottom(bot_raw)

    # OCR 説明（段落）
    desc_raw, desc_conf, _, _, _ = run_ocr_strategy(
        desc_img, params["lang_desc"], params["psm_desc"], params["psm_desc"],
        None, params["bin_methods"], params["dilate_k"], params["min_conf_desc"],
        keep_spaces=True, dbg=dbg, dbg_prefix=f"{index:02d}/desc"
    )
    desc = (desc_raw.replace("〜", "~").replace("～", "~").replace("MPo", "MPa"))

    # ログ用：conf を含めて返すならここで
    # print(f"[{index:02d}] top_conf={top_conf:.1f} bot_conf={bot_conf:.1f} desc_conf={desc_conf:.1f}")

    return top + bottom, desc

# -----------------------------
# メイン処理
# -----------------------------
def parse_band(s: str) -> Tuple[float, float]:
    # "0.70,0.10" -> (0.70, 0.10)
    parts = s.split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("BANDは 'height,offset' の形式で指定してください。例: 0.70,0.10")
    return (float(parts[0]), float(parts[1]))

def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OCR pipeline with CLI, debugging and confidence-aware fallback.")
    p.add_argument("--zip", default=DEFAULT_ZIP, help="入力ZIP (左右中央寄せ済みの円画像)")
    p.add_argument("--meta", default=DEFAULT_META, help="メタJSON (clip_rect/center/radius 等)")
    p.add_argument("--out", default=DEFAULT_OUT_JSON, help="OCR結果の出力JSON")
    p.add_argument("--extract-dir", default=DEFAULT_EXTRACT_DIR, help="ZIP展開先ディレクトリ")
    p.add_argument("--scale", type=float, default=SCALE_DEFAULT, help="画像スケール（メタ→画像座標変換）")
    p.add_argument("--ring-width-ratio", type=float, default=RING_WIDTH_RATIO_DEFAULT, help="リング消去の相対太さ（r比）")
    p.add_argument("--dilate-k", type=int, default=DILATE_K_DEFAULT, help="CLOSEカーネルのサイズ（0で無効）")
    p.add_argument("--top-band", type=parse_band, default=f"{TOP_BAND_DEFAULT[0]},{TOP_BAND_DEFAULT[1]}",
                   help="上段帯 'height,offset' 例: 0.70,0.10")
    p.add_argument("--bot-band", type=parse_band, default=f"{BOT_BAND_DEFAULT[0]},{BOT_BAND_DEFAULT[1]}",
                   help="下段帯 'height,offset' 例: 0.75,0.10")
    p.add_argument("--desc-edge", type=float, default=DESC_EDGE_DEFAULT, help="説明領域の下端（cy - desc_edge * r）")
    p.add_argument("--psm-tag-primary", type=int, default=PSM_TAG_PRIMARY_DEFAULT, help="上/下段のPSM(Primary)")
    p.add_argument("--psm-tag-fallback", type=int, default=PSM_TAG_FALLBACK_DEFAULT, help="上/下段のPSM(Fallback)")
    p.add_argument("--psm-desc", type=int, default=PSM_DESC_DEFAULT, help="説明のPSM")
    p.add_argument("--lang-tag", default=LANG_TAG_DEFAULT, help="上/下段の言語（例: eng）")
    p.add_argument("--lang-desc", default=LANG_DESC_DEFAULT, help="説明の言語（例: jpn+eng）")
    p.add_argument("--whitelist-top", default=WHITELIST_TOP_DEFAULT, help="上段whitelist")
    p.add_argument("--whitelist-bot", default=WHITELIST_BOT_DEFAULT, help="下段whitelist")
    p.add_argument("--min-conf", type=float, default=MIN_CONF_DEFAULT, help="早期確定の最低信頼度")
    p.add_argument("--min-conf-desc", type=float, default=MIN_CONF_DESC_DEFAULT, help="説明の最低信頼度")
    p.add_argument("--debug", action="store_true", help="デバッグ画像の保存を有効化")
    p.add_argument("--debug-dir", default="debug_v5", help="デバッグ画像の保存先ディレクトリ")
    p.add_argument("--tesseract-cmd", default=None, help="tesseract.exe のフルパス（Windows等で必要に応じて）")
    p.add_argument("--tessdata-dir", default=None, help="tessdata ディレクトリ（--tessdata-dir に渡す）")
    return p

def main():
    ap = build_argparser()
    args = ap.parse_args()

    # Tesseract パスを指定したい場合
    if args.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = args.tesseract_cmd

    # tessdata のディレクトリ（言語ファイル）
    if args.tessdata_dir:
        os.environ["TESSDATA_PREFIX"] = args.tessdata_dir  # こちらの方が環境依存減
        # 追加で config に --tessdata-dir を付けたい場合は ocr_with_conf 側で反映も可能

    # パラメータ束
    params: Dict[str, Any] = {
        "scale": float(args.scale),
        "ring_width_ratio": float(args.ring_width_ratio),
        "dilate_k": int(args.dilate_k),
        "top_band": args.top_band if isinstance(args.top_band, tuple) else parse_band(args.top_band),
        "bot_band": args.bot_band if isinstance(args.bot_band, tuple) else parse_band(args.bot_band),
        "desc_edge": float(args.desc_edge),
        "psm_tag_primary": int(args.psm_tag_primary),
        "psm_tag_fallback": int(args.psm_tag_fallback),
        "psm_desc": int(args.psm_desc),
        "lang_tag": args.lang_tag,
        "lang_desc": args.lang_desc,
        "whitelist_top": args.whitelist_top,
        "whitelist_bot": args.whitelist_bot,
        "bin_methods": BIN_METHODS_ORDER_DEFAULT,  # 固定だが、必要なら引数化も容易
        "min_conf": float(args.min_conf),
        "min_conf_desc": float(args.min_conf_desc),
    }

    # ZIP 展開
    extract_dir = Path(args.extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip, "r") as z:
        z.extractall(str(extract_dir))

    # メタ読込
    with open(args.meta, "r", encoding="utf-8") as f:
        meta = json.load(f)

    # デバッグ管理
    dbg_root = Path(args.debug_dir)
    dbg = DebugManager(enable=bool(args.debug), root=dbg_root)

    # 出力 JSON（先頭にページサイズ）
    out = [{"width": PAGE_W, "height": PAGE_H}]

    # 各アイテムの処理
    for i, item in enumerate(meta["items"], start=1):
        img_path = extract_dir / f"circle_{i:02d}.png"
        img = cv2.imread(str(img_path))
        if img is None:
            out.append({
                "center": item["center"], "radius": item["radius"],
                "tag": "", "description": ""
            })
            print(f"[{i:02d}] (missing) tag='' desc=''")
            continue

        tag, desc = ocr_one(img, item, params, dbg, i)
        out.append({
            "center": item["center"], "radius": item["radius"],
            "tag": tag, "description": desc
        })
        print(f"[{i:02d}] tag='{tag}' desc='{(desc[:60] + '...') if len(desc) > 60 else desc}'")

    # 書き出し
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
