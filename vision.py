import cv2
import numpy as np

# Reference colors in HSV (H in 0–179 for OpenCV)
COLOR_MAP_HSV = {
    'black':  (0,   0,   0),
    'brown':  (10, 150,  80),
    'red':    (0,  200, 200),
    'orange': (10, 230, 230),
    'yellow': (25, 230, 230),
    'green':  (60, 200, 200),
    'blue':   (110,200, 200),
    'violet': (170, 70, 140),
    'gray':   (20,  20, 130),
    'white':  (0,   0, 255),
    'gold':   (20, 150, 180),
    'silver': (0,  10, 200),
    'cream' : (10,  70, 230)
}

def closest_color_hsv(hsv):
    """Return the closest color name from COLOR_MAP_HSV using only H and S."""
    h, s, v = hsv
    min_dist = 1e9
    match = None
    for color, ref in COLOR_MAP_HSV.items():
        rh, rs, rv = ref
        # circular distance for hue
        dh = min(abs(h - rh), 180 - abs(h - rh)) / 90.0
        ds = abs(s - rs) / 255.0
        d = np.sqrt(dh*dh + ds*ds)  # ignore V
        if d < min_dist:
            min_dist = d
            match = color
    return match

def preprocess_image(path, work_w=800, work_h=600,
                     crop_ratio_x=0.15, crop_ratio_y=0.15,
                     stretch_h=800,
                     alpha=1.4, beta=40):
    """
    Load image, resize, crop (left/right/top/bottom), stretch vertically,
    and enhance brightness/contrast.
    Returns BGR and HSV versions of the processed image.
    """
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {path}")

    # Resize to a standard size
    img = cv2.resize(img, (work_w, work_h), interpolation=cv2.INTER_AREA)

    # Crop horizontally
    h, w = img.shape[:2]
    x_start = int(w * crop_ratio_x)
    x_end   = int(w * (1 - crop_ratio_x))
    img = img[:, x_start:x_end]

    # Crop vertically
    h, w = img.shape[:2]
    y_start = int(h * crop_ratio_y)
    y_end   = int(h * (1 - crop_ratio_y))
    img = img[y_start:y_end, :]

    # Stretch vertically
    h, w = img.shape[:2]
    img = cv2.resize(img, (w, stretch_h), interpolation=cv2.INTER_LINEAR)

    # Enhance
    img_enhanced = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    # Convert to HSV
    hsv = cv2.cvtColor(img_enhanced, cv2.COLOR_BGR2HSV)

    return img_enhanced, hsv

def detect_band_positions(roi_bgr, threshold=12, sep_factor=45, y_offset_ratio=0.10):
    """
    Given a BGR ROI (the processed image), return x positions of band edges.
    """
    h_roi, w_roi, _ = roi_bgr.shape
    offset = int(y_offset_ratio * h_roi)
    center_y = h_roi // 2 
    center_y = min(max(center_y, 0), h_roi - 1)

    # scan line
    scan_line = roi_bgr[center_y, :, :]
    scan_gray = cv2.cvtColor(scan_line.reshape(1, -1, 3), cv2.COLOR_BGR2GRAY).flatten()
    scan_dx = np.abs(np.diff(scan_gray))

    # edges
    band_pos = np.where(scan_dx > threshold)[0]
    min_sep = int(w_roi / sep_factor)

    filtered = []
    for pos in band_pos:
        if not filtered or abs(pos - filtered[-1]) > min_sep:
            filtered.append(pos)

    return filtered, center_y

def classify_bands(roi_hsv, positions, center_y, half_win=2, debug_img=None):
    """
    For each x in positions, sample a small window around (x, center_y),
    average HSV, and map to closest color name.
    Returns: list of color names, and optionally draws points on debug_img.
    """
    h_roi, w_roi, _ = roi_hsv.shape
    bands = []

    for x in positions:
        x0 = max(x - half_win, 0)
        x1 = min(x + half_win + 1, w_roi)
        y0 = max(center_y - half_win, 0)
        y1 = min(center_y + half_win + 1, h_roi)

        patch = roi_hsv[y0:y1, x0:x1]
        h_mean = np.mean(patch[:, :, 0])
        s_mean = np.mean(patch[:, :, 1])
        v_mean = np.mean(patch[:, :, 2])
        avg_hsv = (h_mean, s_mean, v_mean)

        color = closest_color_hsv(avg_hsv)
        bands.append(color)

        if debug_img is not None:
            cv2.circle(debug_img, (x, center_y), 2, (0, 0, 255), -1)

        print(f"Band at ({x},{center_y}), avg HSV: {avg_hsv}, detected: {color}")

    return bands
