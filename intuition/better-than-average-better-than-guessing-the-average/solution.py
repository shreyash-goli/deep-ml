import numpy as np

def fit_score(actual, predicted):
    # actual, predicted: one number per day
    # return 1 for perfect, 0 for no better than always guessing the average
    actual_arr = np.asarray(actual, dtype=float)
    pred_arr = np.asarray(predicted, dtype=float)
    fit = np.sum((actual_arr - pred_arr) ** 2)
    avg_based = np.sum((actual_arr - np.mean(actual_arr)) ** 2)
    if avg_based == 0:
        return 1 if fit == 0 else 0
    return float(1- fit / avg_based)
