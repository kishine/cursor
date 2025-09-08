import cv2
import pytesseract
import os
import glob

# Set Tesseract OCR path if needed (uncomment and modify the path below for your system)
# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
pytesseract.pytesseract.tesseract_cmd = os.getenv("TESSERACT_CMD", "TESSERACT_CMD")

# List of image files to process
image_files = glob.glob(r"cropped_images_v7\*.png")

# Create output directory
output_dir = "annotated_images"
os.makedirs(output_dir+"\\cropped_images_v7", exist_ok=True)

# Open a text file to save results
with open("text_box_detection_results.txt", "w", encoding="utf-8") as result_file:
    for image_file in image_files:
        # Read image
        image = cv2.imread(image_file)
        if image is None:
            result_file.write(f"{image_file}: Unable to read image.\n")
            continue

        # Convert image to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Use pytesseract to get bounding boxes
        boxes = pytesseract.image_to_data(rgb_image, output_type=pytesseract.Output.DICT)

        result_file.write(f"Results for {image_file}:\n")
        roi = None
        for i in range(len(boxes['text'])):
            text = boxes['text'][i].strip()
            if text:
                x, y, w, h = boxes['left'][i], boxes['top'][i], boxes['width'][i], boxes['height'][i]
                #if roi is not None:
                #    print(y, int(roi[-1]['y']))

                # 同じ列のテキストのROIを統合
                if roi is None:
                    roi = [{'x': f'{x}', 'y':f'{y}', 'w':f'{w}', 'h':f'{h}'}]
                elif abs(y - int(roi[-1]['y'])) <= 5:
                    tmp = {
                        'x': roi[-1]['x'],                                            
                        'y': f"{min([int(roi[-1]['y']), y])}",                              
                        'w': f"{x + w - int(roi[-1]['x'])}",
                        'h': f"{max([int(roi[-1]['h']), h])}"
                    }
                    roi[-1] = tmp
                else:
                    roi.append({'x': f'{x}', 'y':f'{y}', 'w':f'{w}', 'h':f'{h}'})
                    #x, y, w, h = (int(roi[-2]['x']), int(roi[-2]['y']), int(roi[-2]['w']), int(roi[-2]['h']))
                    print(x, y, w, h)
                    # Draw rectangle and label on image
                    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(image, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                    # Write to result file
                    result_file.write(f"  Text: '{text}' at (x={x}, y={y}, w={w}, h={h})\n")

        result_file.write("\n")

        # Save annotated image
        annotated_path = os.path.join(output_dir, f"{image_file}")
        print(annotated_path)
        cv2.imwrite(annotated_path, image)

