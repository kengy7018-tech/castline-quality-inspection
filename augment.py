"""Training-only augmentation. Impellers are round, so any rotation and flips are valid views."""
import cv2, numpy as np

def augment(gray, rng):
    h, w = gray.shape
    if rng.random() < .5:
        gray = gray[:, ::-1]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(0, 360), rng.uniform(.92, 1.08))
    M[:, 2] += rng.uniform(-.04, .04, 2) * (w, h)
    out = cv2.warpAffine(np.ascontiguousarray(gray), M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = out.astype(np.float32)
    out = (out - 128) * rng.uniform(.8, 1.2) + 128 + rng.uniform(-30, 30)
    if rng.random() < .3:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(.3, 1.0))
    if rng.random() < .3:
        out += rng.normal(0, rng.uniform(1, 6), out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)
