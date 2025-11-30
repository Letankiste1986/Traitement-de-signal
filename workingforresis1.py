import cv2
import numpy as np
from scipy.spatial import distance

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
# img = cv2.resize(img, (800, 600))
img_enhanced = cv2.convertScaleAbs(img, alpha=1.5, beta=40)
hsv = cv2.cvtColor(img_enhanced, cv2.COLOR_BGR2HSV)
mask = cv2.inRange(hsv, (5, 40, 100), (35, 180, 255))
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
bands = []  # This will be your output list for further use

if contours:
    c = max(contours, key=cv2.contourArea)
    x, y, w_box, h_box = cv2.boundingRect(c)
    resistor_roi = img_enhanced[y:y+h_box, x:x+w_box]
    center_y = h_box // 2

    # Horizontal scan along center line
    scan_line = resistor_roi[center_y, :, :]
    scan_gray = cv2.cvtColor(scan_line.reshape(1,-1,3), cv2.COLOR_BGR2GRAY).flatten()
    scan_dx = np.abs(np.diff(scan_gray))

    # Find edges above threshold
    band_pos = np.where(scan_dx > 15)[0]
    min_sep = int(w_box/35)  # tweak threshold if needed
    filtered = []
    for pos in band_pos:
        if not filtered or abs(pos - filtered[-1]) > min_sep:
            filtered.append(pos)

    img_marked = img_enhanced.copy()
    for pos in filtered:
        # Sample only one pixel at (center_y, pos)
        pixel_bgr = tuple(resistor_roi[center_y, pos])
        detected = closest_color_bgr(pixel_bgr)
        cv2.circle(img_marked, (x + pos, y + center_y), 2, COLOR_MAP_BGR[detected], -1)  # Smaller dot (radius=2)
        bands.append(detected)
        print(f"Band at ({x + pos},{y + center_y}), pixel BGR: {pixel_bgr}, detected: {detected}")

    print("Detected bands:", bands)
    cv2.imshow("Detected Bands", img_marked)
    
compressed = []
for c in bands:
    if not compressed or compressed[-1] != c:
        compressed.append(c)


lines = []
for i, color in enumerate(compressed):
    if color in ('orange', 'brown'):
        lines.append(color)
        continue
    if (
        color == 'gold'
        and i > 0 and i < len(compressed)-1
        and compressed[i-1] == 'silver'
        and compressed[i+1] == 'silver'
    ):
        lines.append('gold')
digit_map = {
    'black':0,'brown':1,'red':2,'orange':3,'yellow':4,'green':5,
    'blue':6,'violet':7,'gray':8,'white':9
}
multiplier_map = {**{k:10**v for k,v in digit_map.items()}, 'gold':0.1, 'silver':0.01}
tolerance_map = {'brown':1.0, 'red':2.0, 'gold':5.0, 'silver':10.0}  # %


def compute_resistor(bands):

    n = len(bands)
    if n == 3:
        d1, d2, mult = bands
        sig = digit_map[d1] * 10 + digit_map[d2]
        multiplier = multiplier_map[mult]
        tol = None
    elif n == 4:
        d1, d2, mult, tolc = bands
        sig = digit_map[d1] * 10 + digit_map[d2]
        multiplier = multiplier_map[mult]
        tol = tolerance_map.get(tolc, None)
    elif n == 5:
        d1, d2, d3, mult, tolc = bands
        sig = digit_map[d1] * 100 + digit_map[d2] * 10 + digit_map[d3]
        multiplier = multiplier_map[mult]
        tol = tolerance_map.get(tolc, None)
    else :
        printf("bad number of lines")

    resistance = sig * multiplier  
    return resistance, tol

print("compressed:", compressed)
print("extracted lines (bands):", lines)

try:
    R, tol = compute_resistor(lines)
    if R >= 1e6:
        R_str = f"{R/1e6:.3g} MΩ"
    elif R >= 1e3:
        R_str = f"{R/1e3:.3g} kΩ"
    else:
        R_str = f"{R:.3g} Ω"

    if tol is not None:
        print(f"Resistance = {R_str} ±{tol}%")
    else : print('failed tolerance')
except Exception as e:
    print("Could not compute resistor:", e)
    
    
cv2.waitKey(0)
cv2.destroyAllWindows()