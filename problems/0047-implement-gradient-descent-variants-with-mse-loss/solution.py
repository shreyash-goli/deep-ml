import numpy as np

def gradient_descent(X, y, weights, learning_rate, n_epochs, batch_size=1, method='batch'):
    """
    Perform gradient descent optimization.
    
    Args:
        X: Feature matrix of shape (m, n)
        y: Target values of shape (m,)
        weights: Initial weights of shape (n,)
        learning_rate: Step size for gradient descent
        n_epochs: Number of complete passes through the dataset
        batch_size: Size of batches for mini-batch gradient descent (default: 1)
        method: Type of gradient descent ('batch', 'stochastic', or 'mini_batch')
    
    Returns:
        Optimized weights
    """
    # Your code here
    m = len(X)
    if method == 'batch':
        batch_size = m
    elif method == 'stochastic':
        batch_size = 1
    
    for epoch in range(n_epochs):
        for i in range(0, m, batch_size):
            X_b = X[i:i + batch_size]
            y_b = y[i:i + batch_size]
            preds = X_b @ weights
            error = preds - y_b

            grad = (2 / len(X_b)) * (X_b.T @ error)

            weights = weights - learning_rate * grad

    return weights
