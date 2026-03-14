
import cv2
import pytesseract
import os

# chỉnh path tesseract nếu cần
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def ocr_to_bbox_txt(image_path, output_txt="ocr_result.txt", output_img="ocr_bbox.jpg"):

    image = cv2.imread(image_path)
    draw_img = image.copy()

    data = pytesseract.image_to_data(
        image,
        output_type=pytesseract.Output.DICT,
        config="--oem 3 --psm 6"
    )

    n = len(data["text"])
    results = []

    for i in range(n):

        text = data["text"][i].strip()

        if text == "":
            continue

        x = int(data["left"][i])
        y = int(data["top"][i])
        w = int(data["width"][i])
        h = int(data["height"][i])

        x1 = x
        y1 = y

        x2 = x + w
        y2 = y

        x3 = x + w
        y3 = y + h

        x4 = x
        y4 = y + h

        # format line
        line = f"{x1},{y1},{x2},{y2},{x3},{y3},{x4},{y4},{text}"
        results.append(line)

        # draw bbox
        cv2.rectangle(draw_img, (x1, y1), (x3, y3), (0, 255, 0), 2)

        # draw text
        cv2.putText(
            draw_img,
            text,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0,255,0),
            1
        )

    # save txt
    with open(output_txt, "w", encoding="utf-8") as f:
        for r in results:
            f.write(r + "\n")

    # save image bbox
    cv2.imwrite(output_img, draw_img)

    print("TXT saved:", output_txt)
    print("BBOX image saved:", output_img)

    print("\nOCR OUTPUT")
    for r in results:
        print(r)


if __name__ == "__main__":
    ocr_to_bbox_txt("normalized.png")