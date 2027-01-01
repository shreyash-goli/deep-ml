import numpy as np

def divide_on_feature(X, feature_i, threshold):
    # Your code here
    passed = X[:, feature_i] >= threshold
    return [X[passed], X[~passed]]
