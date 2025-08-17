import cv2
import numpy as np
import time

# Start video
video = cv2.VideoCapture(0)
time.sleep(3)
background = 0

# Capture background frames
for i in range(60):
    ret, background = video.read()
background = np.flip(background, axis=1)

while True:
    ret, img = video.read()
    if not ret:
        break
    img = np.flip(img, axis=1)

    # Convert to HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # ---- Range for Red ----
    lower_red1 = np.array([0, 120, 70])
    upper_red1 = np.array([10, 255, 255])
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)

    lower_red2 = np.array([170, 120, 70])
    upper_red2 = np.array([180, 255, 255])
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

    mask = mask1 + mask2

    # ---- Noise Removal ----
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, np.ones((3, 3), np.uint8), iterations=1)

    # Inverse mask
    mask_inv = cv2.bitwise_not(mask)

    # Segment out non-red part from frame
    res1 = cv2.bitwise_and(img, img, mask=mask_inv)

    # Segment out red part from background
    res2 = cv2.bitwise_and(background, background, mask=mask)

    # Final output
    final = cv2.addWeighted(res1, 1, res2, 1, 0)

    cv2.imshow("Invisibility Cloak", final)

    k = cv2.waitKey(1) & 0xFF
    if k == ord('q'):
        break
    elif k == ord('b'):  # Capture new background
        print("Capturing new background...")
        for i in range(60):
            ret, background = video.read()
        background = np.flip(background, axis=1)

video.release()
cv2.destroyAllWindows()
