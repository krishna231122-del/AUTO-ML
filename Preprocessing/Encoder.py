import pandas as pd
import numpy as np

class DataEncoder:
    """
    Handles:
    - Label Encoding
    - One-Hot Encoding
    """

    def __init__(self, strategy="onehot"):
        self.strategy = strategy
        self.label_maps = {}

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        categorical_cols = df.select_dtypes(exclude=np.number).columns

        for col in categorical_cols:
            if self.strategy == "label":
                df[col] = self._label_encode(df[col], col)
            elif self.strategy == "onehot":
                df = self._one_hot_encode(df, col)

        return df

    def _label_encode(self, series, col_name):
        unique_vals = series.unique()
        mapping = {val: idx for idx, val in enumerate(unique_vals)}
        self.label_maps[col_name] = mapping
        return series.map(mapping)

    def _one_hot_encode(self, df, col):
        dummies = pd.get_dummies(df[col], prefix=col)
        df = df.drop(columns=[col])
        df = pd.concat([df, dummies], axis=1)
        return df