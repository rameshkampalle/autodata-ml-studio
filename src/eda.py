import pandas as pd
import numpy as np
import plotly.express as px

def plot_correlation_matrix(df: pd.DataFrame):
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) > 1:
        corr = df[numeric_cols].corr()
        return px.imshow(
            corr, text_auto=".2f", aspect="auto",
            color_continuous_scale="RdBu_r", title="Numeric Feature Correlation Matrix"
        )
    return None

def plot_distribution(df: pd.DataFrame, column: str):
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if column in numeric_cols:
        return px.histogram(df, x=column, marginal="box", title=f"Distribution of {column}")
    else:
        return px.bar(
            df[column].value_counts().reset_index(),
            x=column, y="count", title=f"Frequency of {column}"
        )

def plot_scatter(df: pd.DataFrame, x_col: str, y_col: str, color_col: str = None):
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Disable trendline if X and Y are identical to prevent regression solver issues
    trend = "ols" if (x_col in numeric_cols and color_col is None and x_col != y_col) else None

    # Fix: If x_col and y_col are identical, pass pandas Series directly 
    # to avoid Narwhals duplicate column selection error
    if x_col == y_col:
        return px.scatter(
            x=df[x_col], 
            y=df[y_col], 
            color=df[color_col] if color_col else None,
            labels={"x": x_col, "y": y_col},
            title=f"{y_col} vs {x_col} (Identical Features)"
        )

    return px.scatter(
        df, x=x_col, y=y_col, color=color_col,
        title=f"{y_col} vs {x_col}", trendline=trend
    )