
import easyocr
import cv2
from pathlib import Path

# 1. Image location
image_path = "images/motherboard1.jpg"

# 2. Check whether the image exists
if not Path(image_path).exists():
    print("Image not found!")
    raise SystemExit

# 3. Load the image
image = cv2.imread(image_path)

if image is None:
    print("Could not read the image.")
    raise SystemExit

# 4. Initialise OCR
# English language, CPU mode
reader = easyocr.Reader(['en'], gpu=False)

# 5. Extract text
results = reader.readtext(image)
# Crop the motherboard identification region
# Coordinates based on our OCR output

crop = image[790:880, 260:470]

# Enlarge the cropped image 3 times
enlarged = cv2.resize(
    crop,
    None,
    fx=3,
    fy=3,
    interpolation=cv2.INTER_CUBIC
)

# Convert to grayscale
gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)

# Improve contrast
clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

enhanced = clahe.apply(gray)

# Run OCR again on the cropped region
crop_results = reader.readtext(enhanced)

print("\n--- CROPPED REGION OCR ---")

for bbox, text, confidence in crop_results:
    print(f"Text: {text} | Confidence: {confidence:.2f}")

# Save the processed crop for inspection
cv2.imwrite("outputs/cropped_code.jpg", enhanced)
print("\n--- DETECTED TEXT COORDINATES ---")

for bbox, text, confidence in results:
    print(f"Text: {text}")
    print(f"Coordinates: {bbox}")

print("\n----- EXTRACTED TEXT -----\n")

# 6. Display extracted text and confidence
for bbox, text, confidence in results:
    print(f"Text: {text}")
    print(f"Confidence: {confidence:.2f}")
    print("-------------------------")

# 7. Draw boxes around detected text
for bbox, text, confidence in results:
    points = [(int(x), int(y)) for x, y in bbox]

    for i in range(4):
        cv2.line(
            image,
            points[i],
            points[(i + 1) % 4],
            (0, 255, 0),
            2
        )

# 8. Save the annotated image
Path("outputs").mkdir(exist_ok=True)
cv2.imwrite("outputs/ocr_result.jpg", image)

print("\nAnnotated image saved in outputs/ocr_result.jpg")
import csv
import re

# Combine text detected from full image and cropped image
all_text = " ".join(
    [text for _, text, _ in results] +
    [text for _, text, _ in crop_results]
)

# Remove spaces and special characters
clean_text = re.sub(r'[^A-Z0-9]', '', all_text.upper())

# Find motherboard code (currently supporting MS-XXXX format)
match = re.search(r'MS\d{4}', clean_text)

print("\n----- MOTHERBOARD IDENTIFICATION -----")

if match:
    board_code = match.group()
    board_code = board_code[:2] + "-" + board_code[2:]

    print("Detected code:", board_code)

    # Search our database
    with open("motherboard_database.csv", "r", newline="") as file:
        reader_csv = csv.DictReader(file)

        found = False

        for row in reader_csv:
            if row["board_code"].upper() == board_code:
                print("Manufacturer:", row["manufacturer"])
                print("Possible models:", row["possible_models"])
                print("Identification status:", row["identification_status"])
                found = True
                break

        if not found:
            print("Code detected, but motherboard not found in database.")

else:
    print("Could not identify motherboard code.")