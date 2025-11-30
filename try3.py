import cv2
import numpy as np
from scipy.spatial import distance
import resistor_calc   # your module with process_and_compute

# BGR references for resistor bands
COLOR_MAP_BGR = {
    'black': (0, 0, 0),
    'brown': (42, 42, 165),
    'red': (34, 34, 178),
    'orange': (40, 128, 255),
    'yellow': (0, 255, 255),
    'green': (0, 128, 0),
    'blue': (255, 0, 0),
    'violet': (211, 0, 148),
    'gray': (128, 128, 128),
    'white': (255, 255, 255),
    'gold': (120, 175, 212),
    'silver': (192, 192, 192)
}
def closest_color_bgr(bgr):
    min_dist = 1e9
    match = None
    for color, ref in COLOR_MAP_BGR.items():
        d = distance.euclidean(bgr, ref)
        if d < min_dist:
            min_dist = d
            match = color
    return match

# ---------- Load & normalize image size ----------
img = cv2.imread('resis12.jpg')           # any resolution
WORK_W, WORK_H = 800, 600
img = cv2.resize(img, (WORK_W, WORK_H), interpolation=cv2.INTER_AREA)

# ---------- Crop horizontally to remove cable edges ----------
crop_ratio = 0.15  # 15% removed from left and right; adjust as you like
w = img.shape[1]
x_start = int(w * crop_ratio)
x_end = int(w * (1 - crop_ratio))
img = img[:, x_start:x_end]

# ---------- Enhance (softer for bright images) ----------
img_enhanced = cv2.convertScaleAbs(img, alpha=1.5, beta=10)

# Treat the cropped, enhanced image as ROI
resistor_roi = img_enhanced
h_roi, w_roi, _ = resistor_roi.shape
center_y = h_roi // 2

# ---------- Horizontal scan along center line ----------
scan_line = resistor_roi[center_y, :, :]
scan_gray = cv2.cvtColor(scan_line.reshape(1,-1,3), cv2.COLOR_BGR2GRAY).flatten()
scan_dx = np.abs(np.diff(scan_gray))

# Find edges above threshold
band_pos = np.where(scan_dx > 15)[0]
min_sep = int(w_roi / 35)
filtered = []
for pos in band_pos:
    if not filtered or abs(pos - filtered[-1]) > min_sep:
        filtered.append(pos)

img_marked = resistor_roi.copy()
bands = []
for pos in filtered:
    pixel_bgr = tuple(resistor_roi[center_y, pos])
    detected = closest_color_bgr(pixel_bgr)
    cv2.circle(img_marked, (pos, center_y), 2, COLOR_MAP_BGR[detected], -1)
    bands.append(detected)
    print(f"Band at ({pos},{center_y}), pixel BGR: {pixel_bgr}, detected: {detected}")

print("Detected bands:", bands)

cv2.imshow("Detected Bands", img_marked)

# ---------- Use your module to compute resistance ----------
resistor_calc.process_and_compute(bands)

cv2.waitKey(0)
cv2.destroyAllWindows()
