import numpy as np

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    # Write code here
    arr = np.array(x)
    centered = arr-np.mean(arr)
    variance = float(np.sum(centered ** 2) / (arr.size - 1))
    std_dev = float(np.sqrt(variance))

    return {
    "variance": variance,
    "standard_deviation": std_dev,
}