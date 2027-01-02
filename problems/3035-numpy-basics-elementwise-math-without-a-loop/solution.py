import numpy as np


def rmse(pred, target):
    """Return the root mean squared error as a float."""
    return float(np.sqrt(np.mean((pred - target) ** 2)))


def log_returns(prices):
    """Return ln(p[i+1] / p[i]) for each pair of neighbours."""
    return np.log(prices[1:] / prices [:-1])


def smooth_step(x):
    """Limit x to [0, 1] and return 3t^2 - 2t^3."""
    t = np.clip(x, 0, 1)
    return 3*t**2 - 2*t**3
    
