import cv2
import numpy as np

def harris_corners(gray, img):
    gray = np.float32(gray)
    dst = cv2.cornerHarris(gray, 2, 3, 0.04)

    img_copy = img.copy()
    img_copy[dst > 0.01 * dst.max()] = [255, 0, 0]

    return img_copy