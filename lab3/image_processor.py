import cv2
import numpy as np
from PIL import Image


def pil_to_cv(img):
    return np.array(img)


def cv_to_pil(arr):
    clipped = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(clipped)


def canny_edges(img, low_thresh=100, high_thresh=200):
    arr = pil_to_cv(img)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, low_thresh, high_thresh)
    res = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
    return cv_to_pil(res)


def roberts_edges(img):
    arr = pil_to_cv(img)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    kx = np.array([[1, 0], [0, -1]], dtype=np.float32)
    ky = np.array([[0, 1], [-1, 0]], dtype=np.float32)
    gx = cv2.filter2D(gray, -1, kx)
    gy = cv2.filter2D(gray, -1, ky)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    if mag.max() > 0:
        mag = (mag / mag.max()) * 255.0
    res = cv2.cvtColor(mag.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    return cv_to_pil(res)


def kmeans_segmentation(img, k=4):
    arr = pil_to_cv(img)
    pixels = arr.reshape((-1, 3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(
        pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )
    centers = np.uint8(centers)
    segmented = centers[labels.flatten()].reshape(arr.shape)
    return cv_to_pil(segmented)


def detect_keypoints(img, method="FAST"):
    arr = pil_to_cv(img)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    if method == "SIFT":
        detector = cv2.SIFT_create(nfeatures=400)
    else:
        detector = cv2.FastFeatureDetector_create(threshold=25, nonmaxSuppression=True)
    keypoints = detector.detect(gray, None)
    res = cv2.drawKeypoints(
        arr, keypoints, None, color=(0, 255, 0),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )
    return cv_to_pil(res)


def find_plate_bbox(arr):
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    h_img, w_img = gray.shape

    rect_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rect_kern)

    grad_x = cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=3)
    grad_x = np.absolute(grad_x)
    min_val, max_val = np.min(grad_x), np.max(grad_x)
    if max_val > min_val:
        grad_x = 255.0 * ((grad_x - min_val) / (max_val - min_val))
    grad_x = grad_x.astype(np.uint8)

    grad_x = cv2.GaussianBlur(grad_x, (5, 5), 0)
    grad_x = cv2.morphologyEx(grad_x, cv2.MORPH_CLOSE, rect_kern)
    _, thresh = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    thresh = cv2.erode(thresh, None, iterations=1)
    thresh = cv2.dilate(thresh, None, iterations=2)

    candidates = []

    contours_m, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours_m:
        x, y, w, h = cv2.boundingRect(c)
        candidates.append((x, y, w, h))

    blurred = cv2.bilateralFilter(gray, 11, 17, 17)
    edged = cv2.Canny(blurred, 30, 200)
    closed_edges = cv2.morphologyEx(
        edged, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    )
    contours_c, _ = cv2.findContours(closed_edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours_c:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.025 * peri, True)
        if 4 <= len(approx) <= 6:
            x, y, w, h = cv2.boundingRect(approx)
            candidates.append((x, y, w, h))

    best_box = None
    best_score = -1.0

    for (x, y, w, h) in candidates:
        if w < w_img * 0.07 or w > w_img * 0.85:
            continue
        if h < 12 or h > h_img * 0.4:
            continue
        aspect = w / float(h)
        if not (2.0 <= aspect <= 6.5):
            continue

        roi_gray = gray[y:y + h, x:x + w]
        roi_bh = blackhat[y:y + h, x:x + w]
        if roi_gray.size == 0:
            continue

        brightness = float(np.mean(roi_gray))
        contrast = float(np.std(roi_gray))
        text_energy = float(np.mean(roi_bh))
        aspect_penalty = 1.0 / (1.0 + abs(aspect - 4.4) * 0.35)
        pos_bonus = 1.15 if y > h_img * 0.25 else 0.85

        score = (brightness * 0.4 + contrast * 1.2 + text_energy * 2.0) * aspect_penalty * pos_bonus
        if score > best_score:
            best_score = score
            best_box = (x, y, w, h)

    if best_box is not None:
        x, y, w, h = best_box
        pad_x = int(w * 0.04)
        pad_y = int(h * 0.08)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w_img, x + w + pad_x)
        y2 = min(h_img, y + h + pad_y)
        return (x1, y1, x2 - x1, y2 - y1)

    return None


def detect_license_plate(img, crop_mode=False):
    arr = pil_to_cv(img).copy()
    bbox = find_plate_bbox(arr)
    if bbox is None:
        return None
    x, y, w, h = bbox
    if crop_mode:
        cropped = arr[y:y + h, x:x + w]
        pil_crop = cv_to_pil(cropped)
        if pil_crop.width < 360 and pil_crop.width > 0:
            scale = 360.0 / pil_crop.width
            new_w = 360
            new_h = max(1, int(pil_crop.height * scale))
            pil_crop = pil_crop.resize((new_w, new_h), Image.Resampling.BICUBIC)
        return pil_crop
    cv2.rectangle(arr, (x, y), (x + w, y + h), (0, 255, 0), 4)
    return cv_to_pil(arr)
