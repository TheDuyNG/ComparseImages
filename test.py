import cv2
import numpy as np

from skimage.metrics import structural_similarity
from main import AiDetection
from helper import preview

path_1 = r"D:\Projects\ComparseImages\data_dummy\dummy13\20260429_221417_ch02.jpg"

path_2 = r"D:\Projects\ComparseImages\data_dummy\dummy13\20260429_221452_ch02.jpg"

img1 = cv2.imread(path_1)
img2 = cv2.imread(path_2)

# Grayscale

gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)

gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

#Find the difference between the two images using
norm_img1 = cv2.normalize(gray1, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
norm_img1 = cv2.normalize(gray2, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)


diff = cv2.absdiff(gray1, gray2)

cv2.imshow("diff(img1, img2)", diff)
# thresh = cv2.threshold (diff, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU) [1]
thresh = cv2.adaptiveThreshold(diff, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 15)

cv2.imshow("Threshold", thresh)


ai_detection = AiDetection()
diff_found, img1, img2, diff, thresh = ai_detection.compare_img(img1, img2)


preview(img1, img2, diff, thresh)

print("a")