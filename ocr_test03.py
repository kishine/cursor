import cv2
import os
import glob
import re
import pytesseract
pytesseract.pytesseract.tesseract_cmd = os.getenv("TESSERACT_CMD", "TESSERACT_CMD")
pytesseract.pytesseract.tessdata_dir = os.getenv("TESSDATA_DIR","TESSDATA_DIR")
import numpy as np
import json

def ocr(img_name):
    # 画像の読み込み
    image = cv2.imread(img_name)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 円検出
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=100,
                            param1=100, param2=30, minRadius=30, maxRadius=300)

    if circles is not None:
        circle = np.round(circles[0][0]).astype("int")
        cx, cy, r = circle
        
        # description の行数を検知する
        ss = 4.0
        cnt = 0 # 2回で break
        for s in np.arange(1.5, 2.5, 0.1):
            # 円の上の矩形領域（左右対称）
            top_height = int(r * 0.66 * s) # 0.68
            # 円の上の矩形領域
            top_roi = image[max(0, cy - r - top_height):max(0, cy - r),
                            max(0, cx - r):min(image.shape[1], cx + r)]
            if np.mean(top_roi[0]) > 245.0:
                cnt += 1
                if cnt >= 2:
                    break
                else:
                    cnt = 0
                '''
                if s == 1.5:
                    ss = 1.0 # 仮の値
                elif s == 2.5:
                    ss = 2.3
                elif s == 3.5:
                    ss = 3.3 # 仮の値
                break
                '''
        #top_height = int(r * 0.66 * ss)
        # description の幅を検知する
        cnt = 0 # 2回で break
        for s in np.arange(1.0, 2.5, 0.1):
            # 円の上の矩形領域
            sr = int(s * r)
            top_roi = image[max(0, cy - r - top_height):max(0, cy - r),
                            max(0, cx - sr):min(image.shape[1], cx + sr)]
            if np.mean(top_roi[:,0]) > 250:
                cnt += 1
                if cnt >= 2:
                    break
            else:
                cnt = 0
        top_region = (cx - sr, cy - r - top_height, 2 * sr, top_height)

        inner = cv2.circle(image, (cx, cy), r, (255,255,255),thickness=3)
        # tagの幅を検知する
        tr = int(0.8 * r)
        cnt = 0 # 2回で break
        for s in np.arange(1.0, 2.1, 0.1):
            sr = int(s * r)
            # 円の中の矩形領域
            inner_roi = inner[max(0, cy - tr):min(inner.shape[0], cy + tr),
                            max(0, cx - sr):min(inner.shape[1], cx + sr)]
            if np.mean(inner_roi[:,0]) > 250:
                cnt += 1
                if cnt >= 2:
                    break
            else:
                cnt = 0

        '''
        # 黒背景の画像を作成
        img = np.zeros((tr, 2 * sr, 3), dtype=np.uint8)
        # テキストを描画
        cv2.putText(
            img,
            text='Hello OpenCV!',
            org=(10, 25),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.8,
            color=(255, 255, 255),
            thickness=1
            #lineType=cv2.LINE_AA
        )
        img = 255 - img
        #cv2.imwrite("img.png", cv2.vconcat([inner_roi,255-img]))
        '''

        # OCR実行
        top_text = pytesseract.image_to_string(top_roi, lang='jpn+eng', config='--psm 6').strip()
        top_text = top_text.replace(' ', '')
        cv2.imwrite("img.png", top_roi)
        
        img_c = int(len(inner_roi[:,0])/2)
        inner_config = r'--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_'
        inner_text_u = pytesseract.image_to_string(inner_roi[5:img_c-3,30:-30], lang='eng', config=inner_config).strip()
        inner_text_u = inner_text_u.replace('Pl', 'PI')
        inner_text_u = inner_text_u.replace('Ll', 'LI')
        inner_text_u = inner_text_u.replace('Fl', 'FI')
        inner_text_u = inner_text_u.replace('P1', 'PI')
        inner_text_u = inner_text_u.replace('L1', 'LI')
        inner_text_u = inner_text_u.replace('F1', 'FI')
        inner_text_u = inner_text_u.replace('PL', 'PI')
        inner_text_u = inner_text_u.replace('LL', 'LI')
        inner_text_u = inner_text_u.replace('FL', 'FI')
        inner_text_u = inner_text_u.replace('M', '')
        if inner_text_u.startswith(('I','i','l','|')):
            inner_text_u = '1' + inner_text_u[1:]
        if not inner_text_u.startswith('1'):
            inner_text_u = '1' + inner_text_u
        inner_text_u = re.sub(allowed, '', inner_text_u).upper()
        inner_text_l = pytesseract.image_to_string(inner_roi[img_c+5:], lang='eng', config=inner_config).strip()
        #inner_text_l = re.sub(allowed, '', inner_text_l).upper()
        if not inner_text_l.startswith('K'):
            inner_text_l = 'K' + inner_text_l
        inner_text = inner_text_u + "_" + inner_text_l
        inner_text = inner_text.replace('1P_', '1PI_')
        #inner_text = inner_text.replace('11P', '1P')
        print("円の上のテキスト:")
        print(top_text)
        print("円の中のテキスト:")
        print(inner_text)

        # 円の中の矩形領域（左右対称）
        inner_region = (cx - sr, cy - tr, 2 * sr, 2 * tr)

        # 矩形を描画
        cv2.rectangle(image, (top_region[0], top_region[1]),
                    (top_region[0] + top_region[2], top_region[1] + top_region[3]), (255, 0, 0), 2)
        # 矩形を描画
        cv2.rectangle(image, (inner_region[0], inner_region[1]),
                    (inner_region[0] + inner_region[2], inner_region[1] + inner_region[3]), (0, 255, 0), 2)
        # 結果保存
        cv2.imwrite('annotated_image.jpg', image)

        return [top_text, inner_text]

allowed = r'[^A-Z0-9_]'
def main():
    img_names = glob.glob('cropped_images_v7\\circle_*.png')
    img_names = glob.glob('roi_crops_centered_v2\\circle_*.png')
    meta = []
    for img_name in img_names:
        res = ocr(img_name)
        tmp = {
            "img_name": img_name,
            "equipment": {
                "tag": res[1],
                "description": res[0]
            }
        }
        meta.append(tmp)
    with open('ocr_test03_meta.json', 'w', encoding='utf-8') as f:
        json.dump({'count': len(meta), 'items': meta}, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
