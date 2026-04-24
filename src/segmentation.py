import cv2

def threshold_segmentation(gray):
    _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
    return thresh

def edge_detection(gray):
    return cv2.Canny(gray, 100, 200)

def contour_detection(img, edges):
    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    img_copy = img.copy()
    cv2.drawContours(img_copy, contours, -1, (0,255,0), 2)
    
    return img_copy, contours