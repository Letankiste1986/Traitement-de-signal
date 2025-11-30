import cv2
import numpy as np
from scipy.spatial import distance
import resistor_calc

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

img = cv2.imread('resis1.jpg')
img_enhanced = cv2.convertScaleAbs(img, alpha=1.5, beta=40)
hsv = cv2.cvtColor(img_enhanced, cv2.COLOR_BGR2HSV)
mask = cv2.inRange(hsv, (5, 40, 100), (35, 180, 255))
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
bands = []

if contours:
    c = max(contours, key=cv2.contourArea)
    x, y, w_box, h_box = cv2.boundingRect(c)
    resistor_roi = img_enhanced[y:y+h_box, x:x+w_box]
    center_y = h_box // 2

    scan_line = resistor_roi[center_y, :, :]
    scan_gray = cv2.cvtColor(scan_line.reshape(1,-1,3), cv2.COLOR_BGR2GRAY).flatten()
    scan_dx = np.abs(np.diff(scan_gray))

    band_pos = np.where(scan_dx > 15)[0]
    min_sep = int(w_box/35)
    filtered = []
    for pos in band_pos:
        if not filtered or abs(pos - filtered[-1]) > min_sep:
            filtered.append(pos)

    img_marked = img_enhanced.copy()
    for pos in filtered:
        pixel_bgr = tuple(resistor_roi[center_y, pos])
        detected = closest_color_bgr(pixel_bgr)
        cv2.circle(img_marked, (x + pos, y + center_y), 2, COLOR_MAP_BGR[detected], -1)
        bands.append(detected)
        print(f"Band at ({x + pos},{y + center_y}), pixel BGR: {pixel_bgr}, detected: {detected}")

    print("Detected bands:", bands)
    cv2.imshow("Detected Bands", img_marked)
    
    # Use module
    resistor_calc.process_and_compute(bands)
    
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("No resistor detected. Adjust HSV mask.")
