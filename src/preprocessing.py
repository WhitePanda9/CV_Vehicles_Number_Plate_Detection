import cv2

def load_image(path):
    img = cv2.imread(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def resize_image(img, size=(224,224)):
    return cv2.resize(img, size)

def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)