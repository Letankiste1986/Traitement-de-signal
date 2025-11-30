import cv2
import vision
import resistor_calc

def main():
    # 1) Preprocess image (crop, stretch, enhance)
    img_bgr, img_hsv = vision.preprocess_image('resis12.jpg')

    # 2) Detect band positions along a horizontal line
    positions, center_y = vision.detect_band_positions(img_bgr)

    # 3) Classify bands into color names
    img_marked = img_bgr.copy()
    bands = vision.classify_bands(img_hsv, positions, center_y, debug_img=img_marked)

    print("Detected bands:", bands)

    # 4) Show visualization
    cv2.imshow("Detected Bands", img_marked)

    # 5) Use your resistor_calc module to compute resistance (or just digits)
    resistor_calc.process_and_compute(bands)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()