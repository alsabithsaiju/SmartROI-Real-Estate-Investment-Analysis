# Member 2 - machine learning model (Random Forest)
import json
import os

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

MODEL_PATH = "models/smartroi_house_price_model.pkl"
METRICS_PATH = "models/evaluation_metrics.json"
SCHEMA_PATH = "models/feature_schema.json"


def member2_train_model(df):
    df = df.copy()

    # Remove rows without a target price
    df['SalePrice'] = pd.to_numeric(df['SalePrice'], errors='coerce')
    df = df.dropna(subset=['SalePrice']).copy()

    # Separate input features and target
    y = df['SalePrice'].astype(float)
    X = df.drop(columns=['SalePrice']).copy()

    # Remove a record identifier, if present
    if 'Id' in X.columns:
        X = X.drop(columns=['Id'])

    # Remove entirely empty columns
    X = X.dropna(axis=1, how='all')

    # Remove duplicate feature columns
    X = X.loc[:, ~X.columns.duplicated()].copy()

    # Check data validity
    assert len(X) == len(y)
    assert X.shape[1] > 0
    assert np.isfinite(y).all()
    assert (y > 0).all(), "Review non-positive house prices."

    # 80:20 train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    assert X_train.columns.tolist() == X_test.columns.tolist()

    # Preprocessing pipeline
    numeric_features = X_train.select_dtypes(include=['number']).columns.tolist()
    categorical_features = X_train.select_dtypes(exclude=['number']).columns.tolist()

    numeric_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median'))
    ])

    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

    transformers = []
    if numeric_features:
        transformers.append(('num', numeric_pipeline, numeric_features))
    if categorical_features:
        transformers.append(('cat', categorical_pipeline, categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')

    # Random Forest model (preprocessing + model saved together as one Pipeline)
    model = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ))
    ])

    # Train
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    # Baseline comparison
    baseline = DummyRegressor(strategy='median')
    baseline.fit(X_train, y_train)
    baseline_pred = baseline.predict(X_test)
    baseline_mae = mean_absolute_error(y_test, baseline_pred)

    # Save model, metrics and feature schema
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    metrics = {
        'MAE': float(mae),
        'RMSE': float(rmse),
        'R2': float(r2),
        'Baseline_MAE': float(baseline_mae),
        'Training_rows': int(len(X_train)),
        'Testing_rows': int(len(X_test)),
        'Input_feature_count': int(X.shape[1]),
        'Target_column': 'SalePrice'
    }
    with open(METRICS_PATH, 'w') as f:
        json.dump(metrics, f, indent=4)

    feature_schema = {
        'target_column': 'SalePrice',
        'input_columns': X.columns.tolist(),
        'numeric_features': numeric_features,
        'categorical_features': categorical_features
    }
    with open(SCHEMA_PATH, 'w') as f:
        json.dump(feature_schema, f, indent=4)

    return model, metrics


if __name__ == "__main__":
    _, _metrics = member2_train_model(pd.read_csv("data/cleaned_housing.csv"))
    print(_metrics)
