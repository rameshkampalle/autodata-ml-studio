import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
    r2_score, mean_absolute_error, mean_squared_error
)

def calculate_classification_metrics(y_test, y_pred):
    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "F1-Score": f1_score(y_test, y_pred, average="weighted", zero_division=0)
    }

def calculate_regression_metrics(y_test, y_pred):
    return {
        "R2 Score": r2_score(y_test, y_pred),
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred))
    }

def plot_confusion_matrix(y_test, y_pred):
    labels = np.unique(np.concatenate([y_test, y_pred]))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    return px.imshow(
        cm, x=[str(l) for l in labels], y=[str(l) for l in labels],
        text_auto=True, color_continuous_scale="Blues",
        labels=dict(x="Predicted Label", y="Actual Label"),
        title="Confusion Matrix"
    )

def plot_actual_vs_predicted(y_test, y_pred):
    reg_df = pd.DataFrame({"Actual": y_test, "Predicted": y_pred})
    fig = px.scatter(reg_df, x="Actual", y="Predicted", title="Actual vs. Predicted Scatter Plot", opacity=0.7)
    min_val = min(reg_df["Actual"].min(), reg_df["Predicted"].min())
    max_val = max(reg_df["Actual"].max(), reg_df["Predicted"].max())
    fig.add_shape(type="line", line=dict(dash="dash", color="red"), x0=min_val, y0=min_val, x1=max_val, y1=max_val)
    return fig

def plot_feature_importance(pipeline, feature_names):
    model = pipeline.named_steps["model"]
    importances = None
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_).mean(axis=0) if model.coef_.ndim > 1 else np.abs(model.coef_)

    if importances is not None and len(importances) == len(feature_names):
        fi_df = pd.DataFrame({"Feature": feature_names, "Importance": importances}).sort_values(by="Importance", ascending=True)
        return px.bar(fi_df, x="Importance", y="Feature", orientation="h", title="Feature Importance Scores")
    return None
