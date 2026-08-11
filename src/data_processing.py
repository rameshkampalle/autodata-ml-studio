import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer

def clean_dataset(
    df: pd.DataFrame, 
    drop_dups: bool = True, 
    drop_high_nulls: bool = True, 
    impute_missing: bool = True
) -> pd.DataFrame:
    df_cleaned = df.copy()

    if drop_dups:
        df_cleaned = df_cleaned.drop_duplicates()

    if drop_high_nulls:
        threshold = 0.5 * len(df_cleaned)
        df_cleaned = df_cleaned.dropna(thresh=threshold, axis=1)

    if impute_missing:
        num_cols = df_cleaned.select_dtypes(include=[np.number]).columns
        if len(num_cols) > 0:
            num_imputer = SimpleImputer(strategy="median")
            df_cleaned[num_cols] = num_imputer.fit_transform(df_cleaned[num_cols])

        cat_cols = df_cleaned.select_dtypes(include=["object", "category"]).columns
        if len(cat_cols) > 0:
            cat_imputer = SimpleImputer(strategy="most_frequent")
            df_cleaned[cat_cols] = cat_imputer.fit_transform(df_cleaned[cat_cols])

    return df_cleaned
