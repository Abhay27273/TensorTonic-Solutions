import numpy as np

def one_hot(y: list, num_classes=None) -> np.ndarray:
    """
    Returns a NumPy array with shape (N, K).
    """
    arr = np.array(y)

    if num_classes is None:
        num_classes = int(np.max(arr))+1

    encoded = np.zeros((arr.size, num_classes), dtype = np.float64)

    encoded[np.arange(arr.size), arr] = 1.0

    return encoded
    

    
    