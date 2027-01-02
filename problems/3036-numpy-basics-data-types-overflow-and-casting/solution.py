import numpy as np


def brighten(image, amount):
    """Add amount to a uint8 image, limited to 0..255."""
    return np.clip(image.astype(np.int16) + amount, 0, 255).astype(np.uint8)


def to_unit_range(image):
    """Return a uint8 image as float32 values in [0, 1]."""
    return image.astype(np.float32) / 255


def to_nearest_int(x):
    """Round each float to the nearest whole number as int64."""
    return np.round(x, decimals=0).astype(np.int64)
