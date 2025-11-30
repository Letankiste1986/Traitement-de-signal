import cv2
import numpy as np
from scipy.spatial import distance
import resistor_calc

# UPDATED BGR references for better red/brown distinction
COLOR_MAP_BGR = {
    'black': (0, 0, 0),
    'brown': (19, 69, 139),      # Darker brown
    'red': (0, 0, 220),           # Pure red
    'orange': (0, 140, 255),      
    'yellow': (0, 255, 255),
    'green': (0, 128, 0),
    'blue': (255, 0, 0),
    'violet': (211, 0, 148),
    'gray': (128, 128, 128),
    'white': (255, 255, 255),
    'gold': (30, 215, 255),       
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

# Load image
img = cv2.imread('resis2.jpg')

# Standardize size for consistent processing
img = cv2.resize(img, (800, 600))

# INCREASED LIGHTING: Enhance image with higher brightness
img_enhanced = cv2.convertScaleAbs(img, alpha=1.8, beta=60)  # Was alpha=1.5, beta=40

hsv = cv2.cvtColor(img_enhanced, cv2.COLOR_BGR2HSV)
mask = cv2.inRange(hsv, (5, 40, 100), (35, 180, 255))

# Find resistor contour
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
bands = []

if contours:
    c = max(contours, key=cv2.contourArea)
    x, y, w_box, h_box = cv2.boundingRect(c)
    
    # Auto-crop to resistor region with margin
    margin = 20
    x_crop = max(x - margin, 0)
    y_crop = max(y - margin, 0)
    w_crop = min(w_box + 2*margin, img_enhanced.shape[1] - x_crop)
    h_crop = min(h_box + 2*margin, img_enhanced.shape[0] - y_crop)
    
    # Crop to resistor region
    img_cropped = img_enhanced[y_crop:y_crop+h_crop, x_crop:x_crop+w_crop]
    
    # Now work with cropped image
    resistor_roi = img_cropped
    h_roi, w_roi, _ = resistor_roi.shape
    center_y = h_roi // 2

    # Horizontal scan along center line
    scan_line = resistor_roi[center_y, :, :]
    scan_gray = cv2.cvtColor(scan_line.reshape(1,-1,3), cv2.COLOR_BGR2GRAY).flatten()
    scan_dx = np.abs(np.diff(scan_gray))

    # Find edges above threshold
    band_pos = np.where(scan_dx > 15)[0]
    min_sep = int(w_roi/35)
    filtered = []
    for pos in band_pos:
        if not filtered or abs(pos - filtered[-1]) > min_sep:
            filtered.append(pos)

    img_marked = img_cropped.copy()
    for pos in filtered:
        pixel_bgr = tuple(resistor_roi[center_y, pos])
        detected = closest_color_bgr(pixel_bgr)
        cv2.circle(img_marked, (pos, center_y), 2, COLOR_MAP_BGR[detected], -1)
        bands.append(detected)
        print(f"Band at ({pos},{center_y}), pixel BGR: {pixel_bgr}, detected: {detected}")

    print("Detected bands:", bands)
    
    # Show cropped region with detected bands
    cv2.imshow("Detected Bands (Cropped)", img_marked)
    cv2.imshow("Resistor Region", resistor_roi)
    
    # Use module to compute resistance
    resistor_calc.process_and_compute(bands)
    
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("No resistor detected. Adjust HSV mask.")
