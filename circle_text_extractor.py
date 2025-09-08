import cv2
import pytesseract
import numpy as np
import os
import glob

# Optional: Set Tesseract command path if needed
# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

IMG_PATH = "C:\\Users\\A92018\\Downloads\\AI研修用\\Development\\understand-flow\\cropped_images_v7\\"

def extract_text_from_region(image, region):
    """Extract text from a specified region in the image."""
    print(region)
    x, y, w, h = region
    roi = image[max(0, y):max(0, y+h), max(0, x):max(0, x+w)]

    # Use pytesseract to get bounding boxes
    boxes = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)

    text = pytesseract.image_to_string(roi, lang='jpn+eng')
    return text.strip(), roi

def process_image(image_path):
    """Process a single image to detect circle and extract text from above and inside regions."""
    image = imread_unicode(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    output = {}

    # Detect circles using HoughCircles
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=100,
        param1=100, param2=30, minRadius=30, maxRadius=300
    )

    if circles is not None and len(circles[0]) > 0:
        circle = np.round(circles[0][0]).astype("int")
        x, y, r = circle

        # Define region above the circle
        top_height = int(r * 1.2)
        top_region = (x - r, y - r - top_height, 2 * r, top_height)

        # Define region inside the circle
        inner_region = (x - r, y - r, 2 * r, 2 * r)

        # Extract text from both regions
        text_above, roi = extract_text_from_region(image, top_region)
        cv2.imwrite("roi_sbove_"+os.path.basename(image_path), roi)
        text_inside, roi = extract_text_from_region(image, inner_region)
        cv2.imwrite("roi_inside_"+os.path.basename(image_path), roi)

        output['circle_center'] = (x, y)
        output['text_above_circle'] = text_above
        output['text_inside_circle'] = text_inside
    else:
        output['error'] = 'No circle detected'

    return output

def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    try:
        data = np.fromfile(path, np.uint8)
        img = cv2.imdecode(data, flags)
        return img
    except Exception as e:
        print("読み込みエラー:", e)
        return None

def imwrite_unicode(path, img, params=None):
    try:
        ext = os.path.splitext(path)[1]
        result, encoded = cv2.imencode(ext, img, params)
        if result:
            encoded.tofile(path)
            return True
        else:
            return False
    except Exception as e:
        print("保存エラー:", e)
        return False

def main():
    pytesseract.pytesseract.tesseract_cmd = os.getenv("TESSERACT_CMD", "TESSERACT_CMD")

    # List of image files to process
    image_files = glob.glob(IMG_PATH + "*.png")

    results = {}
    for image_file in image_files:
        if os.path.exists(image_file):
            result = process_image(image_file)
            results[image_file] = result
        else:
            results[image_file] = {'error': 'File not found'}

    # Save results to a text file
    with open("circle_text_extraction_results.txt", "w", encoding="utf-8") as f:
        for fname, data in results.items():
            f.write(f"\n--- {fname} ---\n")
            if 'error' in data:
                f.write(f"Error: {data['error']}\n")
            else:
                f.write(f"Circle center:\n{data['circle_center']}\n")
                f.write(f"Text Above Circle:\n{data['text_above_circle']}\n")
                f.write(f"Text Inside Circle:\n{data['text_inside_circle']}\n")

if __name__ == "__main__":
    main()
