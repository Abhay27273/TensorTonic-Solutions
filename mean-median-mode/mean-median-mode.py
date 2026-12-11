from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """
    arr = np.array(x)
    mean_val = float(np.mean(arr))
    median_val = np.median(arr)
    counts = Counter(arr)
    max_freq = max(counts.values())
    mode_val = min(val for val, freq in counts.items() if freq == max_freq)
    return {
    "mean": mean_val,
    "median": median_val,
    "mode": mode_val,
}

    return result

    
    