import cv2
import matplotlib.pyplot as plt

def preview(img_a, img_b, diff_map, thresh_map):

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharex=True, sharey=True)
    ax = axes.ravel()

    #bgr to rgb
    ax[0].imshow(cv2.cvtColor(img_a, cv2.COLOR_BGR2RGB))
    ax[0].set_title("Original")

    ax[1].imshow(cv2.cvtColor(img_b, cv2.COLOR_BGR2RGB))
    ax[1].set_title("Modified")

    ax[2].imshow(diff_map, cmap='gray')
    ax[2].set_title("Difference Map")

    ax[3].imshow(thresh_map, cmap='gray')
    ax[3].set_title("Threshold")

    plt.tight_layout()
    plt.show()