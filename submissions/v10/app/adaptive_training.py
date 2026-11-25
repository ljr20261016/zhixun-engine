import numpy as np

def tail_metric(errors):
    penalty = np.where(errors > 0, errors / 10, -errors / 13)
    peak = float(penalty.max())
    return peak + float(np.log(np.exp(penalty - peak).mean()))
