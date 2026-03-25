import cv2
import numpy as np

# read our image
image = cv2.imread("contours.png")
cv2.imshow("image", image)

# Convert image from BGR to HSV colorspace, to find colors easier
hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# Define color range. Hue value of purple is from 125 to 160
lower = np.array([125, 255, 255])
upper = np.array([160, 255, 255])

# Filter colors, so only required color remains
purple_pixel_mask = cv2.inRange(hsv_image, lower, upper)
hsv_image = cv2.bitwise_and(hsv_image, hsv_image, mask=purple_pixel_mask)

# Convert back to BGR image and then to grayscale. Grayscale images are simpler to threshold.
image = cv2.cvtColor(hsv_image, cv2.COLOR_HSV2BGR)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
cv2.imshow("gray image", gray)

# Use threshold make image binary
thresh_value = 50  # one can choose arbitrary for his task
thresh, binary_image = cv2.threshold(gray, thresh_value, 255, cv2.THRESH_BINARY)
cv2.imshow("binary image", binary_image)

# find connected components (contours)
contours, _ = cv2.findContours(binary_image, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

# analyze form of contours
count = 0
for cntr in contours:
    # method boundingRect finds minimum upright rectangle covering the contour
    x, y, width, height = cv2.boundingRect(cntr)
    if height > width:
        count += 1

print('Purple contours count: ', count)

# close window if any button is pressed
cv2.waitKey(0)
cv2.destroyAllWindows()
