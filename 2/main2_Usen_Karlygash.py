import cv2
import numpy as np

# read our image
image = cv2.imread("contours.png")
cv2.imshow("image", image)

# Convert image from BGR to HSV colorspace, to find colors easier
hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# RED COLOR RANGES
# Red is split at the 0/180 line
lower_red1 = np.array([0, 100, 100])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([160, 100, 100])
upper_red2 = np.array([180, 255, 255])

# GREEN COLOR RANGE
lower_green = np.array([35, 100, 100])
upper_green = np.array([85, 255, 255])

# Filter colors
mask_red1 = cv2.inRange(hsv_image, lower_red1, upper_red1)
mask_red2 = cv2.inRange(hsv_image, lower_red2, upper_red2)
mask_green = cv2.inRange(hsv_image, lower_green, upper_green)

# Combine masks: (Red1 OR Red2) OR Green
red_mask = cv2.bitwise_or(mask_red1, mask_red2)
combined_mask = cv2.bitwise_or(red_mask, mask_green)

# Apply mask to the image
hsv_image = cv2.bitwise_and(hsv_image, hsv_image, mask=combined_mask)

# Convert back to BGR image and then to grayscale
image = cv2.cvtColor(hsv_image, cv2.COLOR_HSV2BGR)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
cv2.imshow("gray image", gray)

# Use threshold make image binary
thresh_value = 50 
thresh, binary_image = cv2.threshold(gray, thresh_value, 255, cv2.THRESH_BINARY)
cv2.imshow("binary image", binary_image)

# find connected components (contours)
contours, _ = cv2.findContours(binary_image, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

# analyze form of contours
count = 0
for cntr in contours:
    # check area to avoid counting noise/small dots
    if cv2.contourArea(cntr) > 10:
        count += 1

print('Red and Green objects count: ', count)

# close window if any button is pressed
cv2.waitKey(0)
cv2.destroyAllWindows()