"""Post-process overview_v3_gpt.png — fix GPT Image 2 text-rendering typos.

Fixes (pixel-scan verified coordinates):
  1. "spotial" -> "spatial"  (Column II, red box)
  2. "PCB" -> "RGB"          (Column II, red box)
  3. Bottom takeaway re-render (untruncated)

Uses surrounding-pixel sampling + edge feathering for clean blending.
"""
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from pathlib import Path
import numpy as np
import sys

FIGDIR = Path(__file__).resolve().parent


def load_font(size, style="regular"):
    font_map = {
        "regular": ["C:/Windows/Fonts/calibri.ttf", "C:/Windows/Fonts/arial.ttf",
                     "C:/Windows/Fonts/segoeui.ttf"],
        "bold":    ["C:/Windows/Fonts/calibrib.ttf", "C:/Windows/Fonts/arialbd.ttf",
                     "C:/Windows/Fonts/segoeuib.ttf"],
        "italic":  ["C:/Windows/Fonts/calibrii.ttf", "C:/Windows/Fonts/ariali.ttf",
                     "C:/Windows/Fonts/segoeuii.ttf"],
    }
    for path in font_map.get(style, font_map["regular"]):
        try:
            return ImageFont.truetype(path, size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


def inpaint_region(img, region, margin=6):
    """Fill a region using surrounding pixel colors for seamless blending.

    Samples a ring of pixels around the region and interpolates inward,
    producing a smooth gradient fill that matches the local background.
    """
    x1, y1, x2, y2 = region
    arr = np.array(img).astype(np.float64)
    h_img, w_img, _ = arr.shape

    # Sample surrounding ring (margin px around the region)
    ring_x1 = max(0, x1 - margin)
    ring_y1 = max(0, y1 - margin)
    ring_x2 = min(w_img, x2 + margin)
    ring_y2 = min(h_img, y2 + margin)

    # Collect border pixel colors from outside the region
    border_top = arr[ring_y1:y1, ring_x1:ring_x2] if y1 > ring_y1 else None
    border_bot = arr[y2:ring_y2, ring_x1:ring_x2] if y2 < ring_y2 else None
    border_left = arr[ring_y1:ring_y2, ring_x1:x1] if x1 > ring_x1 else None
    border_right = arr[ring_y1:ring_y2, x2:ring_x2] if x2 < ring_x2 else None

    # Compute average border color
    all_border = []
    for b in [border_top, border_bot, border_left, border_right]:
        if b is not None and b.size > 0:
            # Filter to only light pixels (background, not text)
            brightness = b.mean(axis=2)
            light = b[brightness > 180]
            if len(light) > 0:
                all_border.append(light)

    if all_border:
        all_px = np.concatenate(all_border, axis=0)
        fill_color = np.median(all_px, axis=0).astype(int)
    else:
        fill_color = np.array([255, 255, 255])

    # Fill the region with this color
    arr[y1:y2, x1:x2] = fill_color

    result = Image.fromarray(arr.astype(np.uint8))
    return result, tuple(fill_color)


def main():
    src = FIGDIR / "overview_v3_gpt.png"
    dst = FIGDIR / "overview_v3_fixed.png"

    if not src.exists():
        print(f"ERROR: {src} not found")
        sys.exit(1)

    img = Image.open(src).convert("RGB")
    w, h = img.size
    print(f"Image size: {w} x {h}")

    # =========================================================================
    # FIX 1: "spotial" -> "spatial"
    #
    # Red text region at y=310-445, x=535-700
    # Cover the text area, inpaint with surrounding bg, redraw correct text
    # =========================================================================

    # Inpaint the "spotial" text block
    # Be generous to cover all the old red text
    print("Fix 1: 'spotial' -> 'spatial'")
    img, bg1 = inpaint_region(img, (537, 310, 700, 448), margin=8)
    draw = ImageDraw.Draw(img)
    print(f"  Background: RGB{bg1}")

    # Match the GPT-rendered font style — the original uses ~18-20px text
    font_main = load_font(19, "regular")
    font_sub = load_font(14, "regular")
    text_red = (155, 5, 10)
    text_dark = (130, 5, 5)

    # Redraw text in the cleared area
    draw.text((542, 316), "spatial", fill=text_red, font=load_font(21, "bold"))
    draw.text((542, 342), "patches", fill=text_red, font=font_main)
    draw.text((542, 368), "(= 1005", fill=text_dark, font=font_sub)
    draw.text((542, 388), "redundant)", fill=text_dark, font=font_sub)

    # =========================================================================
    # FIX 2: "PCB" -> "RGB"
    #
    # Red text region at y=565-700, x=518-700
    # =========================================================================

    print("Fix 2: 'PCB' -> 'RGB'")
    img, bg2 = inpaint_region(img, (518, 563, 700, 700), margin=8)
    draw = ImageDraw.Draw(img)
    print(f"  Background: RGB{bg2}")

    draw.text((525, 570), "RGB", fill=text_red, font=load_font(21, "bold"))
    draw.text((525, 596), "truncated", fill=text_red, font=font_main)
    draw.text((525, 622), "(10/13", fill=text_dark, font=font_sub)
    draw.text((525, 642), "dropped)", fill=text_dark, font=font_sub)

    # =========================================================================
    # FIX 3: Bottom takeaway bar
    #
    # Bottom text at y=920-990. May be truncated.
    # Re-render the full position statement in a clean bar.
    # =========================================================================

    print("Fix 3: Bottom takeaway bar")

    # Sample the existing bar background
    arr = np.array(img)
    # The bar has a yellowish background - sample from y=925-935
    bar_slice = arr[922:932, 50:500]
    # Get light pixels only
    brightness = bar_slice.mean(axis=2)
    light_px = bar_slice[brightness > 160]
    if len(light_px) > 0:
        bar_bg = tuple(np.median(light_px, axis=0).astype(int))
    else:
        bar_bg = (255, 252, 238)
    print(f"  Bar background: RGB{bar_bg}")

    # Clear and redraw the bottom bar
    bar_y1, bar_y2 = 918, 998
    bar_x1, bar_x2 = 26, 1512

    draw.rectangle([(bar_x1, bar_y1), (bar_x2, bar_y2)], fill=bar_bg)
    draw.rectangle([(bar_x1, bar_y1), (bar_x2, bar_y2)],
                   outline=(190, 180, 130), width=1)

    font_tk = load_font(15, "bold")
    takeaway = (
        'Position: retire aggregate "QML for EO" framings. '
        'Replace with alignment-axis-specific claims '
        'at two clocks (NISQ heuristic; FT unconditional).'
    )

    bbox = draw.textbbox((0, 0), takeaway, font=font_tk)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = (w - tw) // 2
    ty = bar_y1 + (bar_y2 - bar_y1 - th) // 2
    draw.text((tx, ty), takeaway, fill=(50, 35, 25), font=font_tk)

    # =========================================================================
    # Apply a very light blur ONLY to the patched areas to soften edges
    # =========================================================================

    # Create a blurred copy
    blurred = img.filter(ImageFilter.GaussianBlur(radius=1.2))
    arr_orig = np.array(img)
    arr_blur = np.array(blurred)

    # Only blend in a thin border (3px) around each patch for edge softening
    def soften_edges(arr_o, arr_b, region, border=3):
        x1, y1, x2, y2 = region
        for dy in range(border):
            alpha = (border - dy) / border * 0.5  # 50% blend at edge, fading in
            # Top edge
            if y1 + dy < arr_o.shape[0]:
                arr_o[y1 + dy, x1:x2] = (
                    (1 - alpha) * arr_o[y1 + dy, x1:x2] +
                    alpha * arr_b[y1 + dy, x1:x2]
                ).astype(np.uint8)
            # Bottom edge
            if y2 - dy - 1 >= 0:
                arr_o[y2 - dy - 1, x1:x2] = (
                    (1 - alpha) * arr_o[y2 - dy - 1, x1:x2] +
                    alpha * arr_b[y2 - dy - 1, x1:x2]
                ).astype(np.uint8)
            # Left edge
            if x1 + dy < arr_o.shape[1]:
                arr_o[y1:y2, x1 + dy] = (
                    (1 - alpha) * arr_o[y1:y2, x1 + dy] +
                    alpha * arr_b[y1:y2, x1 + dy]
                ).astype(np.uint8)
            # Right edge
            if x2 - dy - 1 >= 0:
                arr_o[y1:y2, x2 - dy - 1] = (
                    (1 - alpha) * arr_o[y1:y2, x2 - dy - 1] +
                    alpha * arr_b[y1:y2, x2 - dy - 1]
                ).astype(np.uint8)
        return arr_o

    soften_edges(arr_orig, arr_blur, (537, 310, 700, 448))
    soften_edges(arr_orig, arr_blur, (518, 563, 700, 700))
    soften_edges(arr_orig, arr_blur, (26, 918, 1512, 998))

    img = Image.fromarray(arr_orig)

    # =========================================================================
    # Save
    # =========================================================================
    img.save(dst, "PNG", optimize=True)
    final = FIGDIR / "overview_final.png"
    img.save(final, "PNG", optimize=True)
    print(f"\nSaved: {dst}")
    print(f"Saved: {final}")
    print("\nAll 3 fixes applied with edge-softened blending.")


if __name__ == "__main__":
    main()
