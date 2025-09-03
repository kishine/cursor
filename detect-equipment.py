'''
fitzを使ってPDFを読み込み、最初のページを画像として取得します。
OpenCVを使って画像を処理し、円を検出します。
検出した円の中心と半径を使って外接四角形の座標を計算し、結果をリストに格納します。
最後に、結果をJSONファイルに書き出します。
'''

import fitz  # PyMuPDF
import cv2
import numpy as np
import json
from PyPDF2 import PdfReader

# PDFファイルから用紙サイズを取得する関数
def get_pdf_page_size(pdf_filename):
    with open(pdf_filename, 'rb') as f:
        reader = PdfReader(f)
        page = reader.pages[0]
        width = float(page.mediabox.width)  # 幅
        height = float(page.mediabox.height)  # 高さ
    return {"width": width, "height": height}

# 円を検出する関数
def detect_circles(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=1, minDist=20, param1=50, param2=30, minRadius=5, maxRadius=100)
    return circles

# 結果をJSONファイルに書き出す関数
def write_results_to_json(results, filename):
    with open(filename, 'w') as json_file:
        json.dump(results, json_file, indent=4)

# メイン処理
def main():
    # PDFファイルを読み込む
    pdf_path = "エンジフローサンプル(チェック済) .pdf"
    doc = fitz.open(pdf_path)

    # 画像を取得
    page = doc.load_page(0)  # 最初のページを取得
    pix = page.get_pixmap()
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)

    # 用紙サイズを取得
    paper_size = get_pdf_page_size(pdf_path)
    # 結果を格納するリスト
    results = [paper_size]

    # 円を検出
    circles = detect_circles(img)  # circlesをここで定義
    print(f"circles: {len(circles[0])}")

    if circles is not None:
        circles = np.uint16(np.around(circles))
        for i in circles[0, :]:
            center = (int(i[0]), int(i[1]))  # 中心座標をintに変換
            radius = int(i[2])                # 半径をintに変換
            
            # 外接四角形の座標を計算
            #top_left_x = int(i[0] - radius)
            #top_left_y = int(i[1] - radius)

            # 半径が大きすぎる場合のチェック
            #if top_left_x < 0:
            #    top_left_x = 0
            #if top_left_y < 0:
            #    top_left_y = 0

            #top_left = (top_left_x, top_left_y)
            #bottom_right = (min(paper_size['width'], int(i[0] + radius)), min(paper_size['height'], int(i[1] + radius)))

            results.append({
                "center": center,
                "radius": radius,
                #"top_left": top_left,
                #"bottom_right": bottom_right
            })    # JSONファイルに書き出す
    write_results_to_json(results, 'output.json')

    # PDFを閉じる
    doc.close()

if __name__ == "__main__":
    main()