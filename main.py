import cv2, ast
import numpy as np

from sklearn.cluster import DBSCAN
from skimage.metrics import structural_similarity
from typing import List

class AiDetection:
    def compare_img(self, img1: np.ndarray, img2: np.ndarray, polygon: List[dict[str, str]] = [], diff_area=50):
        """
        """
        # init varriables
        diff_found = False

        # mask polygon
        mask = self._build_mask(img1=img1, img2=img2, polygon=polygon)

        # Convert images to grayscale
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

        # apply mask
        img1_masked = cv2.bitwise_and(gray1, gray1, mask=mask)
        img2_masked = cv2.bitwise_and(gray2, gray2, mask=mask)

        # Compute SSIM between the two images (the difference between the two images using ssim)
        score, diff = structural_similarity(img1_masked, img2_masked, full=True)
        diff = (diff * 255).astype("uint8")

        diff = cv2.bilateralFilter(diff, 9, 75, 75)

        #Apply threshold
        thresh = cv2.adaptiveThreshold(diff, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 15)

        # Dilation
        kernel = np.ones((5,5), np.uint8)
        thresh = cv2.dilate(thresh, kernel, iterations=2)

        morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, morph_kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, close_kernel)

        contours, hierarchy = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        valid_contours = []
        if contours:
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area > diff_area:
                    x, y, w, h = cv2.boundingRect(cnt)
                    aspect_ratio = w / h if h > 0 else 0

                    if 0.1 <= aspect_ratio <= 10 and w > 3 and h > 3:
                        valid_contours.append(cnt)
                        diff_found = True


        return diff_found, img1, img2, diff, thresh

    def _build_mask(self, img1: np.ndarray, img2: np.ndarray, polygon: List[dict[str, str]]):
        """
        Build a binary mask from polygon/shape definitions.

        - Convert coordinates from original image size → current image size
        - Support shapes:
            + Rectangle: [x1, y1, x2, y2]
            + Circle: bounding box → auto compute center & radius
            + Freehand: list of (x, y) points

        Args:
            polygon_data (list): List of shape dicts:
                {
                    "type": "Rectangle" | "Circle" | "Freehand",
                    "coords": string of coordinates (e.g. "[(x1,y1), (x2,y2), ...]")
                }
            w1, h1 (int): Current image width & height
            orig_w, orig_h (int): Original image width & height

        Returns:
            np.ndarray: Binary mask (uint8)
                - 255: region of interest (ROI)
                - 0: ignored region
        """

        #mask polygon data
        mask = np.zeros(img1.shape[:2], dtype=np.uint8)
        orig_h, orig_w = 480, 640
        h1, w1 = img1.shape[:2]

        #check all
        if not polygon:
            return np.ones(img1.shape[:2], dtype=np.uint8) * 255
        
        for item in polygon:
            coords = ast.literal_eval(item["coords"])
            # Scale origin to current image
            scaled = [(int(x * w1 / orig_w), int(y * h1 / orig_h)) for x, y in coords]

            if item["type"] == "Rectangle":
                x1, y1, x2, y2 = scaled
                cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
            elif item["type"] == "Circle":
                x1, y1, x2, y2 = scaled
                center = ((x1 + x2)//2, (y1 + y2)//2)
                radius = int(np.hypot(x2 - x1, y2 - y1) / 2)
                cv2.circle(mask, center, radius, 255, -1)
            elif item["type"] == "Freehand":
                pts = np.array(scaled, np.int32)
                cv2.fillPoly(mask, [pts], 255)

        return mask
    
    def _draw_contours(self, img1: np.ndarray, img2: np.ndarray, valid_contours = [], draw_box = True, diff_area=100):
        if len(valid_contours) > 1:
            # compute center for each contour
            centers = []
            for cnt in valid_contours:
                M = cv2.moments(cnt)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    centers.append([cx, cy])
            
            if len(centers) > 1:
                # DBSCAN clustering
                eps = min(80, max(20, np.sqrt(img1.shape[0] * img1.shape[1]) / 25))
                clustering = DBSCAN(eps=eps, min_samples=1).fit(centers)
                labels = clustering.labels_
                
                if draw_box:
                    for label in set(labels):
                        if label != -1:
                            cluster_contours = [valid_contours[i] for i, l in enumerate(labels) if l == label]
                            if cluster_contours:
                                # create bounding box for all cluster
                                all_points = np.vstack(cluster_contours)
                                x, y, w, h = cv2.boundingRect(all_points)
                                
                                total_area = sum(cv2.contourArea(cnt) for cnt in cluster_contours)
                                if total_area > diff_area * 5:
                                    color = (0, 0, 255)
                                    thickness = 2
                                elif total_area > diff_area * 2:
                                    color = (0, 165, 255)
                                    thickness = 2
                                else:
                                    continue
                                
                                cv2.rectangle(img2, (x, y), (x + w, y + h), color, thickness)
                                
                                # info_text = f"Areas: {len(cluster_contours)}"
                                # cv2.putText(img2, info_text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            else:
                for cnt in valid_contours:
                    x, y, w, h = cv2.boundingRect(cnt)
                    area = cv2.contourArea(cnt)
                    
                    if area > diff_area * 5:
                        color = (0, 0, 255)  # red
                        thickness = 2
                    elif area > diff_area * 2:
                        color = (0, 165, 255)  # orange
                        thickness = 2
                    # else:
                    #     color = (0, 255, 255)  # yellow
                    #     thickness = 2
                    
                    cv2.rectangle(img2, (x, y), (x + w, y + h), color, thickness)
