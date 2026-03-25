import cv2
import numpy as np

# 1. Load the images
image1 = cv2.imread("image01.png") 
image2 = cv2.imread("image02.png") 

if image1 is None or image2 is None:
    print("Error: Could not find image01.png or image02.png. Check file paths.")
    exit()

# Ensure image2 matches image1 dimensions
if image1.shape != image2.shape:
    image2 = cv2.resize(image2, (image1.shape[1], image1.shape[0]))

# 2. Calculate the absolute difference
diff = cv2.absdiff(image1, image2)

# 3. Convert to grayscale
gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

# 4. Thresholding
_, thresh = cv2.threshold(gray_diff, 30, 255, cv2.THRESH_BINARY)

# 5. Morphological Operations
kernel = np.ones((5, 5), np.uint8)
thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel) 
dilated = cv2.dilate(thresh, kernel, iterations=2)

# 6. Contour Detection
contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

result_full = image2.copy()

for contour in contours:
    if cv2.contourArea(contour) < 500:
        continue
    
    (x, y, w, h) = cv2.boundingRect(contour)
    cv2.rectangle(result_full, (x, y), (x + w, y + h), (0, 255, 0), 2)

# resize ---
desired_width = 500
ratio = desired_width / result_full.shape[1]
dimensions = (desired_width, int(result_full.shape[0] * ratio))

result_small = cv2.resize(result_full, dimensions, interpolation=cv2.INTER_AREA)
# ---------------------------------------------

# 7. Save
cv2.imwrite("result.jpg", result_small)
print(f"Success: Detection result (resized to {desired_width}px) saved to result.jpg")

cv2.imshow("Detection Result", result_small)
cv2.waitKey(0)
cv2.destroyAllWindows()