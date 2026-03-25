import cv2
import numpy as np

# Load original image
image = cv2.imread("original1.jpg")
output = image.copy()

cv2.imshow("Original Image", image)

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
cv2.imshow("Grayscale", gray)

# Reduce noise
blur = cv2.GaussianBlur(gray, (5, 5), 0)
cv2.imshow("Blurred", blur)

# Detect edges using Canny
edges = cv2.Canny(blur, 50, 150)
cv2.imshow("Edges", edges)

# Morphological closing to connect text regions
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
morph = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
cv2.imshow("Morphology Close", morph)

# Dilate to make text regions bigger
kernel2 = np.ones((5, 5), np.uint8)
dilated = cv2.dilate(morph, kernel2, iterations=1)
cv2.imshow("Dilated", dilated)

# Find contours
contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Draw rectangles around detected text
for contour in contours:

    x, y, w, h = cv2.boundingRect(contour)

    # Filter small noise
    if w > 50 and h > 20:

        cv2.rectangle(output,
                      (x, y),
                      (x + w, y + h),
                      (0, 255, 0),
                      2)

# Show result
cv2.imshow("Text Detection Result", output)

# Save result
cv2.imwrite("result.jpg", output)

cv2.waitKey(0)
cv2.destroyAllWindows()