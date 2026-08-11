import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

def detect_task_type(df: pd.DataFrame, target_col: str) -> str:
    is_obj = df[target_col].dtype in ["object", "category"]
    low_cardinality = df[target_col].nunique() < 10
    return "Classification" if (is_obj or low_cardinality) else "Regression"

def build_and_train_pipeline(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list,
    task_type: str,
    model_name: str,
    test_size: float
):
    X = df[feature_cols]
    y = df[target_col]

    num_sub_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_sub_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_sub_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_sub_cols)
        ]
    )

    if task_type == "Classification":
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Decision Tree Classifier": DecisionTreeClassifier(random_state=42),
            "Random Forest Classifier": RandomForestClassifier(random_state=42)
        }
    else:
        models = {
            "Linear Regression": LinearRegression(),
            "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
            "Random Forest Regressor": RandomForestRegressor(random_state=42)
        }

    clf = models[model_name]
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", clf)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    cat_encoder = pipeline.named_steps["preprocessor"].named_transformers_["cat"]
    encoded_cat_names = list(cat_encoder.get_feature_names_out(cat_sub_cols)) if cat_sub_cols else []
    processed_feature_names = num_sub_cols + encoded_cat_names

    return {
        "task": task_type,
        "model_name": model_name,
        "pipeline": pipeline,
        "y_test": y_test,
        "y_pred": y_pred,
        "feature_names": processed_feature_names,
        "target_name": target_col
    }
