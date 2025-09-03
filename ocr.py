import os, json, re, zipfile
from PIL import Image
import pytesseract
pytesseract.pytesseract.tesseract_cmd = "C:\\Users\\A92018\\AppData\\Local\\programs\\Tesseract-OCR\\tesseract.exe"
# https://digi.bib.uni-mannheim.de/tesseract/

# 設定
ZIP_PATH = "roi_crops_centered_v2.zip"
META_PATH = "roi_crops_centered_v2_meta.json"
LANG = "jpn+eng"

# OCRユーティリティ
def ocr_image(img, psm=6):
    config = f"--oem 3 --psm {psm}"
    text = pytesseract.image_to_string(img, lang=LANG, config=config)
    return re.sub(r"\\s+", "", text)

# メタ情報読み込み
with open(META_PATH, "r", encoding="utf-8") as f:
    meta = json.load(f)

page_width = 2384.0
page_height = 1684.0
output = [{"width": page_width, "height": page_height}]

# ZIP展開
with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
    zip_ref.extractall("cropped_images")

# OCR実行
for i, item in enumerate(meta["items"], start=1):
    img_path = os.path.join("cropped_images", f"circle_{i:02d}.png")
    if not os.path.exists(img_path):
        continue
    img = Image.open(img_path)

    tag = ocr_image(img, psm=7)       # 1行想定
    description = ocr_image(img, psm=6)  # 複数行想定

    output.append({
        "center": item["center"],
        "radius": item["radius"],
        "tag": tag,
        "description": description
    })

# JSON保存
with open("output_with_text_ocr.json", "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

print("OCR完了: output_with_text_ocr.json")
