import cv2
import pytesseract
pytesseract.pytesseract.tesseract_cmd = "C:\\Users\\A92018\\AppData\\Local\\programs\\Tesseract-OCR\\tesseract.exe"
pytesseract.pytesseract.tessdata_dir = "C:\\Users\\A92018\\AppData\\Local\\programs\\Tesseract-OCR\\tessdata"

# 画像を読み込む
image_path = r'debug_v7\04\desc\_roi_bin_ADAPTIVE.png'
image = cv2.imread(image_path)

# グレースケールに変換
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# 二値化
_, binary = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

# OCRを実行
text = pytesseract.image_to_string(binary, lang='jpn+eng')  # 言語を適切に設定

print("OCR結果:", text)