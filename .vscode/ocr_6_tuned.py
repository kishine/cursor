# -*- coding: utf-8 -*-
"""
ocr_6_tuned.py

- 下段桁補正の強化: --bot-min-digits, --bot-pad-left
- 下段専用 PSM: --psm-bot-primary / --psm-bot-fallback
- アップサンプル: --upsample
- user-words / user-patterns の導入
- 説明テキストの後処理を拡充
- conf の出力（--emit-conf）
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

# ----------- Utils -----------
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
            dp[j] = min(dp[j] + 1, dp[j-1] + 1, prev + (ca != cb))
            prev = cur
    return dp[-1]

def best_top(s: str) -> str:
    s = re.sub(r'[^A-Z0-9]', '', norm(s.upper()))
    s = rep_common(s)
    if not s.startswith('1') and s:
        if s[0] in {'I','l','|'}:
            s = '1' + s[1:]
        else:
            s = '1' + s
    return min(TOP_CHOICES, key=lambda t: edit_distance(s, t))

def fix_bottom_param(s: str, min_digits: int = 4, pad_left: bool = True) -> str:
    s = re.sub(r'[^A-Z0-9]', '', norm(s.upper()))
    s = rep_common(s)
    if not s.startswith('K'):
        s = 'K' + (s[1:] if len(s) >= 1 else '')
        if not s: s = 'K'
    if len(s) < 2 or s[1] != '1':
        s = 'K1' + (s[2:] if len(s) >= 2 else '')
        if len(s) < 2: s = 'K1'
    body = re.sub(r'[^0-9]', '', s[2:])
    tail = ''
    m = re.search(r'[A-Z]$', s)
    if m: tail = m.group(0)
    # 桁補正（左詰めゼロ埋めで先頭0欠落に強くする）
    if len(body) < min_digits:
        body = (body.rjust(min_digits, '0') if pad_left else body.ljust(min_digits, '0'))
    return 'K1' + body + tail

def clamp(xa, ya, xb, yb, W, H):
    xa, xb = int(max(0, xa)), int(min(W, xb))
    ya, yb = int(max(0, ya)), int(min(H, yb))
    return None if xb <= xa or yb <= ya else (xa, ya, xb, yb)

# ----------- Preprocess -----------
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

# ----------- OCR core -----------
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
        if not t: 
            continue
        words.append(t)
        try:
            ci = float(c)
            if ci >= 0:
                confs.append(ci)
        except: 
            pass
    if keep_spaces:
        text = " ".join(words)
        text = re.sub(r"[\t\r\n]+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
    else:
        text = "".join(words)
        text = re.sub(r"\s+", "", text)
    conf = float(np.mean(confs)) if confs else 0.0
    return norm(text), conf

class DebugManager:
    def __init__(self, enable: bool, root: Path):
        self.enable = enable
        self.root = root
        if self.enable:
            self.root.mkdir(parents=True, exist_ok=True)
    def save_img(self, relpath: str, img: Optional[np.ndarray]):
        if not self.enable or img is None:
            return
        out_path = self.root / relpath
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), img)

def run_ocr_strategy(gray_region: Optional[np.ndarray], lang: str,
                     psm_primary: int, psm_fallback: int, whitelist: Optional[str],
                     bin_methods: List[str], dilate_k: int, min_conf: float,
                     keep_spaces: bool, dbg: DebugManager, dbg_prefix: str,
                     upsample: float, extra_cfg: str) -> Tuple[str, float, np.ndarray, str, int]:
    if gray_region is None:
        return "", 0.0, None, "", -1

    # アップサンプルしてから処理（小文字/ドットの欠落対策）
    if upsample and upsample > 1.0:
        gray_region = cv2.resize(gray_region, None, fx=upsample, fy=upsample, interpolation=cv2.INTER_CUBIC)
        dbg.save_img(f"{dbg_prefix}/_upsampled.png", gray_region)

    best = {"text":"", "conf":-1.0, "bw":None, "method":"", "psm":-1}
    bins = {}
    for m in bin_methods:
        bw = preprocess(gray_region, m, dilate_k)
        bins[m] = bw
        dbg.save_img(f"{dbg_prefix}/bin/{m}.png", bw)

    trials = [(bin_methods[0], psm_primary), (bin_methods[0], psm_fallback)]
    if len(bin_methods) > 1:
        trials += [(bin_methods[1], psm_primary), (bin_methods[1], psm_fallback)]

    for idx, (method, psm) in enumerate(trials, 1):
        bw = bins[method]
        text, conf = ocr_with_conf(bw, lang, psm, whitelist, keep_spaces, extra_cfg)
        if idx == 1:
            best = {"text":text, "conf":conf, "bw":bw, "method":method, "psm":psm}
            if re.search(r"[A-Za-z0-9\u3040-\u30FF\u4E00-\u9FFF]", text) and conf >= min_conf:
                dbg.save_img(f"{dbg_prefix}/used.png", bw)
                return text, conf, bw, method, psm
            continue
        if conf > best["conf"]:
            best = {"text":text, "conf":conf, "bw":bw, "method":method, "psm":psm}

    if best["bw"] is not None:
        dbg.save_img(f"{dbg_prefix}/used.png", best["bw"])
    return best["text"], best["conf"], best["bw"], best["method"], best["psm"]

# 説明の後処理（軽めの規則）
def normalize_desc(s: str) -> str:
    if not s:
        return s
    t = s
    repl = [
        (r"MP(?:g|go|ac|o)\b", "MPa"),
        (r"([0-9])7h\b", r"\1/h"),
        (r"\bNo(?:r|ri|ar)i?:", "Nor:"),
        (r"～|〜", "~"),
        # 誤読しやすい半角/全角スペース
        (r"\s+", " "),
    ]
    for pat, rep in repl:
        t = re.sub(pat, rep, t)
    return t.strip()

# ----------- Main per-item -----------
def ocr_one(img: np.ndarray, item: dict, params: Dict[str, Any], dbg: DebugManager, index: int):
    x0, y0, x1, y1 = item["clip_rect"]
    cx, cy = item["center"]
    r = item["radius"]

    SCALE = float(params["scale"])
    cx_img = (cx - x0) * SCALE
    cy_img = (cy - y0) * SCALE
    r_img = r * SCALE
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    no_ring = draw_ring_kill(gray, cx_img, cy_img, r_img, params["ring_width_ratio"])
    dbg.save_img(f"{index:02d}/_ring_killed.png", no_ring)

    th, toff = params["top_band"]
    top_rect = clamp(cx_img - 0.9*r_img, cy_img - th*r_img,
                     cx_img + 0.9*r_img, cy_img - toff*r_img, W, H)
    bh, boff = params["bot_band"]
    bot_rect = clamp(cx_img - 0.9*r_img, cy_img + boff*r_img,
                     cx_img + 0.9*r_img, cy_img + (boff+bh)*r_img, W, H)
    desc_rect = clamp(0, 0, W, int(cy_img - params["desc_edge"]*r_img), W, H)

    def crop(rect):
        if rect is None: return None
        xa, ya, xb, yb = rect
        return no_ring[ya:yb, xa:xb]

    top_img  = crop(top_rect);  dbg.save_img(f"{index:02d}/top/_crop.png", top_img)
    bot_img  = crop(bot_rect);  dbg.save_img(f"{index:02d}/bot/_crop.png", bot_img)
    desc_img = crop(desc_rect); dbg.save_img(f"{index:02d}/desc/_crop.png", desc_img)

    extra_cfg = []
    if params.get("user_words"):
        extra_cfg.append(f"--user-words {params['user_words']}")
    if params.get("user_patterns"):
        extra_cfg.append(f"--user-patterns {params['user_patterns']}")
    extra_cfg = " ".join(extra_cfg)

    top_raw, top_conf, _, top_method, top_psm = run_ocr_strategy(
        top_img, params["lang_tag"],
        params["psm_tag_primary"], params["psm_tag_fallback"],
        params["whitelist_top"], params["bin_methods"], params["dilate_k"],
        params["min_conf"], False, dbg, f"{index:02d}/top",
        params["upsample"], extra_cfg
    )
    top = best_top(top_raw)

    bot_raw, bot_conf, _, bot_method, bot_psm = run_ocr_strategy(
        bot_img, params["lang_tag"],
        params["psm_bot_primary"], params["psm_bot_fallback"],
        params["whitelist_bot"], params["bin_methods"], params["dilate_k"],
        params["min_conf"], False, dbg, f"{index:02d}/bot",
        params["upsample"], extra_cfg
    )
    bottom = fix_bottom_param(bot_raw, min_digits=params["bot_min_digits"], pad_left=params["bot_pad_left"])

    desc_raw, desc_conf, _, desc_method, desc_psm = run_ocr_strategy(
        desc_img, params["lang_desc"],
        params["psm_desc"], params["psm_desc"],
        None, params["bin_methods"], params["dilate_k"],
        params["min_conf_desc"], True, dbg, f"{index:02d}/desc",
        params["upsample"], extra_cfg
    )
    desc = normalize_desc(desc_raw)

    tag = top + bottom
    conf = {
        "top": {"conf": top_conf, "method": top_method, "psm": top_psm},
        "bot": {"conf": bot_conf, "method": bot_method, "psm": bot_psm},
        "desc": {"conf": desc_conf, "method": desc_method, "psm": desc_psm},
    }
    return tag, desc, conf

# ----------- CLI & main -----------
def parse_band(s: str) -> Tuple[float, float]:
    parts = s.split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("BANDは 'height,offset' の形式。例: 0.70,0.10")
    return (float(parts[0]), float(parts[1]))

def build_argparser():
    p = argparse.ArgumentParser(description="OCR pipeline tuned with stronger bottom normalization, upsampling, and dictionaries.")
    p.add_argument("--zip", default="roi_crops_centered_v2.zip")
    p.add_argument("--meta", default="roi_crops_centered_v2_meta.json")
    p.add_argument("--out", default="output_with_text_ocr_v6.json")
    p.add_argument("--extract-dir", default="cropped_images_v6")
    p.add_argument("--scale", type=float, default=2.0)
    p.add_argument("--ring-width-ratio", type=float, default=0.06)
    p.add_argument("--dilate-k", type=int, default=1)
    p.add_argument("--top-band", type=parse_band, default="0.70,0.10")
    p.add_argument("--bot-band", type=parse_band, default="0.75,0.10")
    p.add_argument("--desc-edge", type=float, default=1.05)
    p.add_argument("--psm-tag-primary", type=int, default=7)
    p.add_argument("--psm-tag-fallback", type=int, default=13)
    p.add_argument("--psm-bot-primary", type=int, default=8)
    p.add_argument("--psm-bot-fallback", type=int, default=13)
    p.add_argument("--psm-desc", type=int, default=6)
    p.add_argument("--lang-tag", default="eng")
    p.add_argument("--lang-desc", default="jpn+eng")
    p.add_argument("--whitelist-top", default="1LIAFPI")
    p.add_argument("--whitelist-bot", default="K0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    p.add_argument("--min-conf", type=float, default=60)
    p.add_argument("--min-conf-desc", type=float, default=50)
    p.add_argument("--upsample", type=float, default=1.8)
    p.add_argument("--bot-min-digits", type=int, default=4)
    p.add_argument("--bot-pad-left", action="store_true", default=True)
    p.add_argument("--debug", action="store_true")
    p.add_argument("--debug-dir", default="debug_v6")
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
        "scale": float(args.scale),
        "ring_width_ratio": float(args.ring_width_ratio),
        "dilate_k": int(args.dilate_k),
        "top_band": args.top_band if isinstance(args.top_band, tuple) else parse_band(args.top_band),
        "bot_band": args.bot_band if isinstance(args.bot_band, tuple) else parse_band(args.bot_band),
        "desc_edge": float(args.desc_edge),
        "psm_tag_primary": int(args.psm_tag_primary),
        "psm_tag_fallback": int(args.psm_tag_fallback),
        "psm_bot_primary": int(args.psm_bot_primary),
        "psm_bot_fallback": int(args.psm_bot_fallback),
        "psm_desc": int(args.psm_desc),
        "lang_tag": args.lang_tag,
        "lang_desc": args.lang_desc,
        "whitelist_top": args.whitelist_top,
        "whitelist_bot": args.whitelist_bot,
        "bin_methods": ["OTSU", "ADAPTIVE"],
        "min_conf": float(args.min_conf),
        "min_conf_desc": float(args.min_conf_desc),
        "upsample": float(args.upsample),
        "bot_min_digits": int(args.bot_min_digits),
        "bot_pad_left": bool(args.bot_pad_left),
        "user_words": args.user_words,
        "user_patterns": args.user_patterns,
    }

    extract_dir = Path(args.extract_dir); extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip, "r") as z:
        z.extractall(str(extract_dir))
    with open(args.meta, "r", encoding="utf-8") as f:
        meta = json.load(f)

    dbg = DebugManager(enable=bool(args.debug), root=Path(args.debug_dir))
    out = [{"width": PAGE_W, "height": PAGE_H}]

    for i, item in enumerate(meta["items"], start=1):
        img_path = extract_dir / f"circle_{i:02d}.png"
        img = cv2.imread(str(img_path))
        if img is None:
            out.append({"center": item["center"], "radius": item["radius"], "tag": "", "description": ""})
            print(f"[{i:02d}] (missing) tag='' desc=''")
            continue

        tag, desc, conf = ocr_one(img, item, params, dbg, i)
        rec = {"center": item["center"], "radius": item["radius"], "tag": tag, "description": desc}
        if args.emit_conf:
            rec["conf"] = conf
        out.append(rec)
        log_desc = (desc[:60] + "...") if len(desc) > 60 else desc
        print(f"[{i:02d}] tag='{tag}' desc='{log_desc}'")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
