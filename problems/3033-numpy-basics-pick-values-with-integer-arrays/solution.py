import numpy as np


def take_columns(X, order):
    """Return the columns of X at the positions in order."""
    return X[:, order]


def pick_per_row(scores, labels):
    """Return scores[i, labels[i]] for every row i."""
    return scores[np.arange(len(labels)), labels]


def one_hot(labels, n_classes):
    """Return an (n, n_classes) float array with one 1 per row."""
    retmatrix = np.zeros((len(labels), n_classes))

    for i in range(len(labels)):
        retmatrix[i, labels[i]] = 1
    
    return retmatrix
