import pandas as pd
import numpy as np
import sklearn as sk
class Scaler:
    """
    Handles:
    - Standard Scaling
    - MinMax Scaling
    """

    def standard_scale(self, series, col):
        mean = series.mean()
        std = series.std()

        self.file[col] = {"mean": mean, "std": std}

        return (series - mean) / std

    def minmax_scale(self, series, col):
        min_val = series.min()
        max_val = series.max()

        self.minmax[col] = {"min": min_val, "max": max_val}

        return (series - min_val) / (max_val - min_val)
