"""Photo degradations. Training calls augment(image, max_s, seed): max_s is 1.0 for photo augmentation, max_strength(epoch, 15) for curriculum.
The robustness test calls degrade() with one kind at one strength. Rules for every degradation:
input and output are grayscale uint8 (H, W), dark ink on light paper, same shape (never resize or crop); strength 0 = unchanged, 1 = hard but readable;
randomness only from rng (same seed, same output); fill new pixels with paper color (np.median(image)), not black; under ~10 ms per image; numpy, cv2, PIL only."""

import cv2
import numpy as np

TRAIN_KINDS = ("shadow", "low_light", "tilt", "blur", "low_res")
TEST_KINDS = ("jpeg", "noise")
KINDS = TRAIN_KINDS + TEST_KINDS


def _uint8(pixels):
    """Round and clip before converting so intensities never wrap around."""
    return np.clip(np.rint(pixels), 0, 255).astype(np.uint8)


# Applies one degradation; checks inputs and output shape.
def degrade(image, kind, strength, seed):
    if kind not in KINDS:
        raise ValueError(f"unknown degradation {kind!r}; expected one of {KINDS}")
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"strength must be in [0, 1], got {strength}")
    if (not isinstance(image, np.ndarray) or image.ndim != 2
            or image.dtype != np.uint8 or image.size == 0):
        raise ValueError("image must be a nonempty grayscale uint8 (H, W) array")
    if strength == 0:
        return image.copy()
    rng = np.random.default_rng(seed)
    out = _FUNCTIONS[kind](image, strength, rng)
    assert out.shape == image.shape and out.dtype == np.uint8, f"{kind} changed shape or dtype"
    return out


# Shaky hand or missed focus: Gaussian or motion blur.
def _blur(image, strength, rng):
    # Cap the blur for small crops, where individual strokes may be tiny.
    max_sigma = min(2.0, max(0.5, min(image.shape) * 0.035))
    sigma = strength * max_sigma
    if rng.random() < 0.5:
        return cv2.GaussianBlur(image, (0, 0), sigmaX=sigma,
                                borderType=cv2.BORDER_REPLICATE)

    # A normalized line kernel approximates motion during exposure.
    max_length = min(7, max(3, 2 * int(max_sigma) + 1))
    radius = max_length // 2
    angle = rng.uniform(0, np.pi)
    dx = int(round(radius * np.cos(angle)))
    dy = int(round(radius * np.sin(angle)))
    kernel = np.zeros((max_length, max_length), dtype=np.float32)
    cv2.line(kernel, (radius - dx, radius - dy),
             (radius + dx, radius + dy), 1.0, 1)
    kernel /= kernel.sum()
    # Blending makes the strength continuous even for discrete kernel sizes.
    kernel *= strength
    kernel[radius, radius] += 1.0 - strength
    return cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REPLICATE)


# Hand or phone blocking light: a soft elliptical shadow.
def _shadow(image, strength, rng):
    h, w = image.shape
    y, x = np.ogrid[:h, :w]
    cx, cy = rng.uniform(0.0, 1.0, size=2)
    rx, ry = rng.uniform(0.25, 0.65, size=2)
    # Use normalized coordinates so wide equation crops work too.
    distance = ((x / max(w - 1, 1) - cx) / rx) ** 2
    distance = distance + ((y / max(h - 1, 1) - cy) / ry) ** 2
    mask = np.exp(-0.5 * distance).astype(np.float32)
    return _uint8(image.astype(np.float32) * (1.0 - 0.55 * strength * mask))


# Dim room: reduce contrast while darkening the paper.
def _low_light(image, strength, rng):
    # At strength 1, black maps to 20 and white to about 153.
    # This keeps dark ink distinguishable from the dim background.
    return _uint8(image.astype(np.float32) * (1.0 - 0.48 * strength)
                  + 20.0 * strength)


# Crooked photo: rotate in the original canvas, without cutting off symbols.
def _tilt(image, strength, rng):
    h, w = image.shape
    angle = 15.0 * strength * rng.choice([-1.0, 1.0])
    theta = np.deg2rad(angle)
    c, s = abs(np.cos(theta)), abs(np.sin(theta))
    # Fit the entire rotated image inside the original canvas. The affine
    # zoom-out avoids clipping even when the equation fills the crop.
    scale = min(1.0, w / (w * c + h * s), h / (w * s + h * c))
    matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, scale)
    return cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT,
                          borderValue=float(np.median(image)))


# Far-away or cheap camera: downsample and restore original dimensions.
def _low_res(image, strength, rng):
    h, w = image.shape
    scale = 1.0 - 0.75 * strength
    small = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


# Test only: JPEG encode/decode with progressively lower quality.
def _jpeg(image, strength, rng):
    quality = max(10, round(100 - 90 * strength))
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    if decoded is None:
        raise RuntimeError("JPEG decoding failed")
    return decoded


# Test only: approximate shot noise plus signal-independent read noise.
def _noise(image, strength, rng):
    pixels = image.astype(np.float32)
    # Signal-dependent variance models photon shot noise; the constant
    # variance floor models electronic read noise (Gaussian approximation).
    sigma = strength * np.sqrt(16.0 ** 2 + 24.0 ** 2 * pixels / 255.0)
    grain = rng.standard_normal(image.shape, dtype=np.float32)
    return _uint8(pixels + sigma * grain)


_FUNCTIONS = {
    "blur": _blur,
    "shadow": _shadow,
    "low_light": _low_light,
    "tilt": _tilt,
    "low_res": _low_res,
    "jpeg": _jpeg,
    "noise": _noise,
}


# Zero-indexed epochs: start at 0.2, reach 1.0 at epoch 9 of 15.
def max_strength(epoch, num_epochs):
    if num_epochs < 1 or not 0 <= epoch < num_epochs:
        raise ValueError("epoch must be in [0, num_epochs), with num_epochs >= 1")
    if num_epochs == 1:
        return 1.0
    ramp_end = min(num_epochs - 1, max(1, round(0.6 * num_epochs)))
    return min(1.0, 0.2 + 0.8 * epoch / ramp_end)


# 20% clean; otherwise apply 1-2 TRAIN_KINDS in their defined order.
def augment(image, max_s, seed):
    if not 0.0 <= max_s <= 1.0:
        raise ValueError("max_s must be in [0, 1]")
    rng = np.random.default_rng(seed)
    if max_s == 0 or rng.random() < 0.2:
        return image.copy()
    count = int(rng.integers(1, 3))
    indices = sorted(rng.choice(len(TRAIN_KINDS), size=count, replace=False))
    out = image.copy()
    for index in indices:
        strength = float(rng.uniform(0, max_s))
        child_seed = int(rng.integers(2**31))
        out = degrade(out, TRAIN_KINDS[index], strength, child_seed)
    return out
