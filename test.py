import cv2
from main import AiDetection
from helper import preview

path_1 = r"D:\Projects\ComparseImages\data_dummy\dummy13\20260429_221417_ch02.jpg"

path_2 = r"D:\Projects\ComparseImages\data_dummy\dummy13\20260429_221452_ch02.jpg"

img1 = cv2.imread(path_1)
img2 = cv2.imread(path_2)

ai_detection = AiDetection()
diff_found, img1, img2, diff, thresh = ai_detection.compare_img(img1, img2)


preview(img1, img2, diff, thresh)

print("a")