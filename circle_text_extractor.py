import cv2
import pytesseract
import numpy as np
import os

# Optional: Set Tesseract command path if needed
# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

def extract_text_from_region(image, region):
    """Extract text from a specified region in the image."""
    x, y, w, h = region
    roi = image[max(0, y):max(0, y+h), max(0, x):max(0, x+w)]
    text = pytesseract.image_to_string(roi, lang='jpn+eng')
    return text.strip()

def process_image(image_path):
    """Process a single image to detect circle and extract text from above and inside regions."""
    image = cv2.imread(image_path)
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
        text_above = extract_text_from_region(image, top_region)
        text_inside = extract_text_from_region(image, inner_region)

        output['circle_center'] = (x, y)
        output['text_above_circle'] = text_above
        output['text_inside_circle'] = text_inside
    else:
        output['error'] = 'No circle detected'

    return output

def main():
    # List of image files to process
    image_files = [
        "UploadedImage0.jpg", "UploadedImage1.jpg", "UploadedImage2.jpg",
        "UploadedImage3.jpg", "UploadedImage4.jpg", "UploadedImage5.jpg",
        "UploadedImage6.jpg", "UploadedImage7.jpg", "UploadedImage8.jpg",
        "UploadedImage9.jpg", "UploadedImage10.jpg"
    ]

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
                f.write(f"Text Above Circle:\n{data['text_above_circle']}\n")
                f.write(f"Text Inside Circle:\n{data['text_inside_circle']}\n")

if __name__ == "__main__":
    main()
