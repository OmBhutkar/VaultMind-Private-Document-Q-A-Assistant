"""
Image preprocessing for OCR.

Guiding rule: only clean up what is actually wrong with the image.
Aggressive binarisation destroys thin handwritten strokes, so it is NOT applied
here. We do a quality check first and skip work the image doesn't need.
"""

import cv2
import numpy as np

# Below this Laplacian variance the image is considered blurry.
BLUR_THRESHOLD = 100.0
# Target height for the long side; OCR degrades on very small images.
MIN_LONG_SIDE = 1000
MAX_LONG_SIDE = 2400


# --------------------------------------------------------------------------- #
# Quality check
# --------------------------------------------------------------------------- #

def assess_quality(image: np.ndarray) -> dict:
    """Cheap heuristics describing what (if anything) needs fixing."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_brightness = float(gray.mean())
    contrast = float(gray.std())
    h, w = gray.shape[:2]
    long_side = max(h, w)

    return {
        "width": w,
        "height": h,
        "blur_score": round(blur_score, 2),
        "is_blurry": blur_score < BLUR_THRESHOLD,
        "brightness": round(mean_brightness, 2),
        "contrast": round(contrast, 2),
        "low_contrast": contrast < 40,
        "too_small": long_side < MIN_LONG_SIDE,
        "too_large": long_side > MAX_LONG_SIDE,
    }


# --------------------------------------------------------------------------- #
# Individual steps
# --------------------------------------------------------------------------- #

def resize_to_range(image: np.ndarray) -> np.ndarray:
    """Scale so the long side sits in a range PaddleOCR handles well."""
    h, w = image.shape[:2]
    long_side = max(h, w)

    if MIN_LONG_SIDE <= long_side <= MAX_LONG_SIDE:
        return image

    target = MIN_LONG_SIDE if long_side < MIN_LONG_SIDE else MAX_LONG_SIDE
    scale = target / float(long_side)
    interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=interp)


def deskew(image: np.ndarray, max_angle: float = 15.0) -> np.ndarray:
    """
    Corrects small page rotation using the minimum-area rectangle of dark pixels.
    Large rotations are left to PaddleOCR's own orientation classifier.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    # Otsu here is only used to FIND the angle, never fed to the OCR engine.
    thresh = cv2.threshold(gray, 0, 255,
                           cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    coords = cv2.findNonZero(thresh)
    if coords is None:
        return image

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = 90 + angle
    if abs(angle) < 0.3 or abs(angle) > max_angle:
        return image  # nothing meaningful to fix

    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(image, matrix, (w, h),
                          flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def denoise(image: np.ndarray) -> np.ndarray:
    """Gentle colour-preserving denoise; keeps stroke edges intact."""
    return cv2.fastNlMeansDenoisingColored(image, None, 5, 5, 7, 21)


def enhance_contrast(image: np.ndarray) -> np.ndarray:
    """
    CLAHE on the L channel of LAB. Local, so it lifts faint handwriting without
    blowing out the rest of the page the way equalizeHist() would.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def sharpen(image: np.ndarray) -> np.ndarray:
    """Unsharp mask — helps mildly blurry phone photos."""
    blurred = cv2.GaussianBlur(image, (0, 0), 3)
    return cv2.addWeighted(image, 1.5, blurred, -0.5, 0)


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #

def preprocess_image(image_path: str, out_path: str | None = None):
    """
    Reads an image, applies only the corrections it needs, and optionally writes
    the cleaned version to `out_path`.

    Returns (processed_image, quality_report, path_used_for_ocr)
    """
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    quality = assess_quality(image)
    steps = []

    if quality["too_small"] or quality["too_large"]:
        image = resize_to_range(image)
        steps.append("resize")

    deskewed = deskew(image)
    if deskewed is not image:
        image = deskewed
        steps.append("deskew")

    if quality["blur_score"] < BLUR_THRESHOLD * 4:
        # Noisy/soft image: denoise then sharpen.
        image = denoise(image)
        steps.append("denoise")

    if quality["is_blurry"]:
        image = sharpen(image)
        steps.append("sharpen")

    if quality["low_contrast"]:
        image = enhance_contrast(image)
        steps.append("clahe")

    quality["steps_applied"] = steps

    path_for_ocr = image_path
    if steps and out_path:
        cv2.imwrite(out_path, image)
        path_for_ocr = out_path

    return image, quality, path_for_ocr
