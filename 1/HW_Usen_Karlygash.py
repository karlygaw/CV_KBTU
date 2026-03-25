import math
import cv2
import numpy as np

image = np.zeros((500, 700, 3), dtype=np.uint8)
image.fill(250)

# Rectangle BGR (235, 175, 0)
cv2.rectangle(image, (150, 100), (550, 400), (235, 175, 0), -1)

def draw_ornament(img, x_center, y_start, y_end, count):
    color = (0, 255, 255)
    step = (y_end - y_start) // count
    
    for i in range(count):
        y = y_start + i * step
        # line
        cv2.line(img, (x_center, y), (x_center, y + step), color, 2)
        # polylines
        pts_left = np.array([[x_center, y+5], [x_center-20, y+15], [x_center-5, y+30]], np.int32)
        pts_right = np.array([[x_center, y+5], [x_center+20, y+15], [x_center+5, y+30]], np.int32)
        
        cv2.polylines(img, [pts_left], False, color, 2)
        cv2.polylines(img, [pts_right], False, color, 2)

draw_ornament(image, 175, 110, 390, 8)

eagle_color = (0, 255, 255)

# left wing
pts_left_wing = np.array([
    [380, 330],
    [300, 340],
    [330, 350],
    [360, 340]
], np.int32)
cv2.fillPoly(image, [pts_left_wing], eagle_color)

# right wing
pts_right_wing = np.array([
    [380, 330],
    [460, 340],
    [430, 350],
    [400, 340]
], np.int32)
cv2.fillPoly(image, [pts_right_wing], eagle_color)

# tail
pts_tail = np.array([
    [360, 340],
    [400, 340],
    [380, 370]
], np.int32)
cv2.fillPoly(image, [pts_tail], eagle_color)

# circle
center = (380, 250)
cv2.circle(image, center, 45, (0, 255, 255), -1)

# sun rays
for i in range(24):
    angle = i * (2 * math.pi / 24)
    ex = int(center[0] + 80 * math.cos(angle))
    ey = int(center[1] + 80 * math.sin(angle))
    cv2.line(image, center, (ex, ey), (0, 255, 255), 2)

# putText
cv2.putText(image, "Kazakhstan Flag style", (150, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

# result
cv2.imshow("Drawing in OpenCV", image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# saving
cv2.imwrite("homework1_flag.jpg", image)
