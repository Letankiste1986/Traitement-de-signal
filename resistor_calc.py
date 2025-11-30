"""
resistor_calc.py
Module extracted from your working code
"""

digit_map = {
    'black':0,'brown':1,'red':2,'orange':3,'yellow':4,'green':5,
    'blue':6,'violet':7,'gray':8,'white':9
}
multiplier_map = {**{k:10**v for k,v in digit_map.items()}, 'gold':0.1, 'silver':0.01}
tolerance_map = {'brown':1.0, 'red':2.0, 'gold':5.0, 'silver':10.0}

def compress_bands(bands):
    """Remove consecutive duplicates"""
    compressed = []
    for c in bands:
        if not compressed or compressed[-1] != c:
            compressed.append(c)
    return compressed

def filter_bands(compressed):
    """
    Keep:
      - orange, brown, black always
      - gold if it is between background colors (gray/silver)
    Ignore other colors.
    """
    lines = []
    n = len(compressed)

    BACKGROUND = {'gray', 'silver','cream'}

    for i, color in enumerate(compressed):
        # Always keep digit colors you care about
        if color in ('orange', 'brown', 'black','red','violet','blue','green','yellow'):
            if color in ('white','black') :
                if 0 < i < n-1:
                    prev_c = compressed[i-1]
                    next_c = compressed[i+1]
                    if (prev_c in BACKGROUND) and (next_c in BACKGROUND):
                            continue
                    else : lines.append(color)
            else :
                lines.append(color)
            continue

        # Gold rule: keep if neighbors are background colors
        if color == 'gold' and 0 < i < n-1:
            prev_c = compressed[i-1]
            next_c = compressed[i+1]
            if (prev_c in BACKGROUND) and (next_c in BACKGROUND):
                lines.append('gold')
            continue

        # Everything else (gray, silver, white, etc.) is ignored

    return lines


def compute_resistor(bands):
    """Your exact compute function"""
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
    else:
        print("bad number of lines")
        return None, None

    resistance = sig * multiplier  
    return resistance, tol

def process_and_compute(bands):
    """Run your full pipeline"""
    compressed = compress_bands(bands)
    lines = filter_bands(compressed)

    # NEW: if the first useful band is gold, reverse the order
    if lines and lines[0] == 'gold':
        lines = list(reversed(lines))

    print("compressed:", compressed)
    print("extracted lines (bands):", lines)

    try:
        R, tol = compute_resistor(lines)
        if R is None:
            print("bad number of lines")
            return

        if R >= 1e6:
            R_str = f"{R/1e6:.3g} MΩ"
        elif R >= 1e3:
            R_str = f"{R/1e3:.3g} kΩ"
        else:
            R_str = f"{R:.3g} Ω"

        if tol is not None:
            print(f"Resistance = {R_str} ±{tol}%")
        else:
            print('failed tolerance')
    except Exception as e:
        print("Could not compute resistor:", e)

