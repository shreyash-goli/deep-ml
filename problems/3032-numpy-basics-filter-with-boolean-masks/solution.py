import numpy as np


def rows_in_range(X, col, low, high):
    """Return the rows with low <= X[row, col] <= high."""
    mask = (X[:, col] >= low) & (X[:, col] <= high)
    return X[mask]


def fraction_above(x, threshold):
    """Return the fraction of entries strictly greater than threshold."""
    mask = x[x > threshold]
    return mask.size / x.size


def cap_values(x, limit, replacement):
    """Return a copy of x with entries above limit replaced."""
    return np.where(x > limit, replacement, x)
