import pandas as pd
import numpy as np
class DataCleaner:
    """
    Handles:
    - Missing values
    - Duplicate rows
    - Basic outlier removal (IQR method)
    """

    def __init__(self, missing_strategy="auto", remove_duplicates=True, handle_outliers=False):
        self.missing_strategy = missing_strategy
        self.remove_duplicates = remove_duplicates
        self.handle_outliers = handle_outliers
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        if self.remove_duplicates:
            df = self.remove_duplicate(df)

        df = self.handle_Missing(df)

        if self.handle_outliers:
            df = self._handle_outliers(df)

        return df

    def remove_duplicate(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.drop_duplicates()

    def handle_Missing(self, df: pd.DataFrame) -> pd.DataFrame:
        numeric_cols = df.select_dtypes(include=np.number).columns
        categorical_cols = df.select_dtypes(exclude=np.number).columns

        # Numeric columns
        for col in numeric_cols:
            if df[col].isnull().sum() > 0:
                if self.missing_strategy == "mean":
                    df[col].fillna(df[col].mean(), inplace=True)
                elif self.missing_strategy == "median" or self.missing_strategy == "auto":
                    df[col].fillna(df[col].median(), inplace=True)
                else:
                    df[col].fillna(0, inplace=True)

        # Categorical columns
        for col in categorical_cols:
            if df[col].isnull().sum() > 0:
                df[col].fillna(df[col].mode()[0], inplace=True)

        return df

    def _handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        numeric_cols = df.select_dtypes(include=np.number).columns

        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1

            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR

            df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]

        return df