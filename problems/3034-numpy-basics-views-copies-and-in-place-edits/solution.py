import numpy as np


def shares_data(a, b):
    """Return True if a and b overlap in memory."""
    return bool(np.shares_memory(a, b))


def without_first_column(X):
    """Return a new array like X with zeros in the first column."""
    Y = X.copy()
    Y[:, 0] = 0
    return Y


def scale_block(X, rows, cols, factor):
    """Multiply one block of X by factor, in place."""
    X[rows[0]:rows[1], cols[0]:cols[1]] *= factor
