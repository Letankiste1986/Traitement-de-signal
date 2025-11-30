import cv2
import numpy as np
from scipy.spatial import distance
import resistor_calc

# Reference colors in HSV (H in 0–179 for OpenCV)
COLOR_MAP_HSV = {
    'black':  (0,   0,   0),
    'brown':  (10, 150,  80),
    'red':    (0,  200, 200),
    'orange': (10, 230, 230),
    'yellow': (25, 200, 230),
    'green':  (60, 200, 200),
    'blue':   (110,200, 200),
    'violet': (170,70, 140),
    'gray':   (20,   20, 130),
    'white':  (0,   0, 255),
    'gold':   (20, 150, 180),
    'silver': (0,  10, 200),
    'cream' : (10, 70, 230)
}

def closest_color_hsv(hsv):
    h, s, v = hsv
    min_dist = 1e9
    match = None
    for color, ref in COLOR_MAP_HSV.items():
        rh, rs, rv = ref

        # Use ONLY H and S (ignore V)
        # circular distance for hue
        dh = min(abs(h - rh), 180 - abs(h - rh)) / 90.0
        ds = abs(s - rs) / 255.0

        d = np.sqrt(dh*dh + ds*ds)   # no dv here
        if d < min_dist:
            min_dist = d
            match = color
    return match

# ---------- Load & normalize image size ----------
img = cv2.imread('resis11.jpg')           # any resolution
WORK_W, WORK_H = 800, 600
img = cv2.resize(img, (WORK_W, WORK_H), interpolation=cv2.INTER_AREA)

# ---------- Crop horizontally to reduce leads ----------
crop_ratio_x = 0.15        # 15% from left and right
h, w = img.shape[:2]
x_start = int(w * crop_ratio_x)
x_end   = int(w * (1 - crop_ratio_x))
img = img[:, x_start:x_end]

# ---------- Crop vertically to reduce empty space ----------
crop_ratio_y = 0.15        # 15% from top and bottom
h, w = img.shape[:2]
y_start = int(h * crop_ratio_y)
y_end   = int(h * (1 - crop_ratio_y))
img = img[y_start:y_end, :]

# ---------- Stretch vertically so resistor looks taller ----------
h, w = img.shape[:2]
STRETCH_H = 800            # make vertical dimension larger
img = cv2.resize(img, (w, STRETCH_H), interpolation=cv2.INTER_LINEAR)

# ---------- Gentle enhancement ----------
img_enhanced = cv2.convertScaleAbs(img, alpha=1.4, beta=40)

# Work on entire cropped & stretched image
resistor_roi_bgr = img_enhanced
resistor_roi_hsv = cv2.cvtColor(resistor_roi_bgr, cv2.COLOR_BGR2HSV)

h_roi, w_roi, _ = resistor_roi_bgr.shape
offset = int(0.10 * h_roi)      # move line slightly down from center
center_y = h_roi // 2 
center_y = min(max(center_y, 0), h_roi - 1)

# ---------- Horizontal scan along center line ----------
scan_line = resistor_roi_bgr[center_y, :, :]
scan_gray = cv2.cvtColor(scan_line.reshape(1,-1,3), cv2.COLOR_BGR2GRAY).flatten()
scan_dx = np.abs(np.diff(scan_gray))

# Find edges above threshold
band_pos = np.where(scan_dx > 12)[0]
min_sep = int(w_roi / 45)       # controls number of points
filtered = []
for pos in band_pos:
    if not filtered or abs(pos - filtered[-1]) > min_sep:
        filtered.append(pos)

img_marked = resistor_roi_bgr.copy()
bands = []

# window half-size for averaging
half_win = 2  # window = 5x5

for pos in filtered:
    x = pos
    y = center_y
    x0 = max(x - half_win, 0)
    x1 = min(x + half_win + 1, w_roi)
    y0 = max(y - half_win, 0)
    y1 = min(y + half_win + 1, h_roi)

    patch = resistor_roi_hsv[y0:y1, x0:x1]
    # average HSV in this window
    h_mean = np.mean(patch[:,:,0])
    s_mean = np.mean(patch[:,:,1])
    v_mean = np.mean(patch[:,:,2])
    avg_hsv = (h_mean, s_mean, v_mean)

    detected = closest_color_hsv(avg_hsv)
    cv2.circle(img_marked, (x, y), 2, (0, 0, 255), -1)
    bands.append(detected)
    print(f"Band at ({x},{y}), avg HSV: {avg_hsv}, detected: {detected}")

print("Detected bands:", bands)

cv2.imshow("Detected Bands", img_marked)

# ---------- Use your module to compute resistance ----------
resistor_calc.process_and_compute(bands)

cv2.waitKey(0)
cv2.destroyAllWindows()
