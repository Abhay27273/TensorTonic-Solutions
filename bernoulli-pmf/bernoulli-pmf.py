import numpy as np

def bernoulli_pmf_and_moments(x: list, p: float) -> dict:
    """
    Returns a dictionary with pmf, mean, and variance.
    """
    # Write code here
    x_arr = np.array(x)
    pmf = np.where(x_arr==1, p, 1.0-p)
    mean_pal = float(p)
    variance = (p*(1.0-p))
    return {"pmf": pmf, "mean": mean_pal, "variance": variance}
