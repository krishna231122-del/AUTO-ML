import pandas as pd
import numpy as np
import sklearn as sk
import seaborn as sns
class DataScaler:
    """
    Handles:
    - Standard Scaling
    - MinMax Scaling
    """
    
    def _standard_scale(self, series, col):
        mean = series.mean()
        std = series.std()

        self.params[col] = {"mean": mean, "std": std}

        return (series - mean) / std

    def _minmax_scale(self, series, col):
        min_val = series.min()
        max_val = series.max()

        self.params[col] = {"min": min_val, "max": max_val}

        return (series - min_val) / (max_val - min_val)