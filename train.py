from pathlib import Path
import ast
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "tmdb dataset.csv"
MODEL_PATH = BASE_DIR / "model.joblib"

NUMERIC_FEATURES = ["budget", "runtime", "release_year"]
CATEGORICAL_FEATURES = ["genre", "original_language", "production_country"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "revenue"


def first_list_value(value):
    """Return the first item from TMDB's stringified list columns."""
    try:
        parsed = ast.literal_eval(value) if isinstance(value, str) else []
        if isinstance(parsed, list) and parsed:
            return str(parsed[0])
    except (ValueError, SyntaxError):
        pass
    return "Unknown"


def prepare_data(frame):
    data = pd.DataFrame(index=frame.index)
    data["budget"] = pd.to_numeric(frame["budget"], errors="coerce")
    data["runtime"] = pd.to_numeric(frame["runtime"], errors="coerce")
    data["release_year"] = pd.to_datetime(
        frame["release_date"], errors="coerce"
    ).dt.year
    data["genre"] = frame["genres"].apply(first_list_value)
    data["original_language"] = frame["original_language"].fillna("Unknown").astype(str)
    data["production_country"] = frame["production_countries"].apply(first_list_value)
    return data[FEATURES]


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. Keep 'tmdb dataset.csv' beside train.py."
        )

    print("Loading movie dataset...")
    frame = pd.read_csv(DATA_PATH)
    required = {"budget", "runtime", "genres", "original_language", "production_countries", "release_date", TARGET}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    y = pd.to_numeric(frame[TARGET], errors="coerce")
    # Zero-revenue rows generally represent unknown/unreported revenue, not a
    # reliable observed box-office result, so they are excluded from training.
    valid = y.notna() & (y > 0)
    X = prepare_data(frame.loc[valid])
    y = np.log1p(y.loc[valid].astype(float))

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=250,
            min_samples_leaf=2,
            max_features=0.9,
            random_state=42,
            n_jobs=-1,
        )),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Training on {len(X_train):,} rows; testing on {len(X_test):,} rows...")
    model.fit(X_train, y_train)

    predicted = np.maximum(0, np.expm1(model.predict(X_test)))
    actual = np.expm1(y_test)
    print(f"Test MAE:  {mean_absolute_error(actual, predicted):,.0f}")
    print(f"Test RMSE: {np.sqrt(mean_squared_error(actual, predicted)):,.0f}")
    print(f"Test R²:   {r2_score(actual, predicted):.3f}")

    joblib.dump(model, MODEL_PATH)
    print(f"Saved trained pipeline to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
