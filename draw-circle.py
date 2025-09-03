'''
このコードでは、output.jsonから座標を読み込み、output.pdfに赤い円を描画します。
output.jsonの構造に応じて、座標の取得部分を調整する必要があるかもしれません。
'''
import json
from reportlab.lib.pagesizes import A3  # A3サイズをインポート
from reportlab.pdfgen import canvas

# output.jsonから座標を読み込む
with open('output.json', 'r') as f:
    data = json.load(f)

# PDFに円を描く
def draw_circles(pdf_filename, coordinates):
    c = canvas.Canvas(pdf_filename, pagesize=A3)  # A3横サイズを指定
    for coord in coordinates:
        x, y = coord['center']  # centerから座標を取得
        radius = coord.get('radius', 10)  # radiusを取得、デフォルトは10
        c.setFillColorRGB(1, 0, 0)  # 赤色
        c.circle(x, y, radius, fill=1)  # 指定された半径で円を描く
    c.save()

# 座標のリストを取得
draw_circles('output.pdf', data)  # dataはリストなのでそのまま渡す