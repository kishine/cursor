import cv2
import numpy as np

# 画像の読み込み
image = cv2.imread('cropped_images_v7\\circle_03.png')
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# 円検出（Hough変換）
circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=100,
                           param1=100, param2=30, minRadius=30, maxRadius=300)

if circles is not None:
    circle = np.round(circles[0][0]).astype("int")
    cx, cy, r = circle

    # 円の上の矩形領域（左右対称）
    top_height = int(r * 1.2)
    top_region = (cx - r, cy - r - top_height, 2 * r, top_height)

    # 円の中の矩形領域（左右対称）
    inner_region = (cx - r, cy - r, 2 * r, 2 * r)

    # 矩形を描画
    cv2.rectangle(image, (top_region[0], top_region[1]),
                  (top_region[0] + top_region[2], top_region[1] + top_region[3]), (255, 0, 0), 2)
    cv2.rectangle(image, (inner_region[0], inner_region[1]),
                  (inner_region[0] + inner_region[2], inner_region[1] + inner_region[3]), (0, 255, 0), 2)

    # 結果保存
    cv2.imwrite('annotated_image.jpg', image)
