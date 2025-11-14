import argparse
from pathlib import Path
import json
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import joblib
import pickle

# sklearn imports
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC

# Optional XGBoost
try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except Exception:
    _HAS_XGB = False

DEFAULT_CSV = Path("C:/Project/Customer purchase/Data/customer_purchase_data.csv")
REQUIRED_FEATURES = ['Age', 'AnnualIncome', 'Gender', 'LoyaltyProgram', 'DiscountsAvailed']
TARGET_COL = 'PurchaseStatus'


def resolve_input_path(path_str: str) -> Path:
    p = Path(path_str) if path_str else DEFAULT_CSV
    if not p.exists():
        raise FileNotFoundError(f"Data file not found at: {p}")
    return p


def load_and_prepare(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if TARGET_COL not in df.columns:
        raise ValueError(f"CSV must contain target column '{TARGET_COL}'")
    missing = [c for c in REQUIRED_FEATURES + [TARGET_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df[REQUIRED_FEATURES + [TARGET_COL]].copy()
    df = df.drop_duplicates().reset_index(drop=True)

    # Convert Gender encoding: 0 = Male, 1 = Female
    df['Gender'] = df['Gender'].replace({'Male': 0, 'Female': 1})
    df['LoyaltyProgram'] = df['LoyaltyProgram'].replace({'No': 0, 'Yes': 1})

    return df


def build_pipeline(numeric_features, estimator):
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    preproc = ColumnTransformer([
        ("num", num_pipe, numeric_features)
    ], remainder="passthrough")
    pipe = Pipeline([("preproc", preproc), ("clf", estimator)])
    return pipe


def main(args):
    data_path = resolve_input_path(args.data)
    print(f"📂 Loading data from: {data_path}")
    df = load_and_prepare(data_path)

    X = df[REQUIRED_FEATURES].copy()
    y = df[TARGET_COL].copy()

    numeric_features = ['Age', 'AnnualIncome', 'Gender', 'LoyaltyProgram', 'DiscountsAvailed']

    # Encode target if categorical
    label_enc = None
    if y.dtype == object or str(y.dtype).startswith("category"):
        label_enc = LabelEncoder()
        y = label_enc.fit_transform(y)
        joblib.dump(label_enc, "target_label_encoder.pkl")
        print("✅ Saved target_label_encoder.pkl")

    # Save metadata
    metadata = {
        "required_features": REQUIRED_FEATURES,
        "numeric_features": numeric_features,
        "categories": {"Gender": [0, 1], "LoyaltyProgram": [0, 1]}
    }

    # Candidate models
    candidate_models = {
        "LogisticRegression": LogisticRegression(max_iter=1500),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
        "KNN": KNeighborsClassifier(),
        "DecisionTree": DecisionTreeClassifier(random_state=42),
        "SVM": SVC(probability=True)
    }
    if _HAS_XGB:
        candidate_models["XGBoost"] = XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42)

    results = []
    fitted = {}

    for name, clf in candidate_models.items():
        pipe = build_pipeline(numeric_features, clf)
        print(f"🔍 Evaluating {name} via 5-fold CV...")
        try:
            scores = cross_val_score(pipe, X, y, cv=5, scoring="accuracy", n_jobs=-1)
            mean_score = float(scores.mean())
            std_score = float(scores.std())
            results.append({"model": name, "cv_mean_accuracy": mean_score, "cv_std": std_score})
            pipe.fit(X, y)
            fitted[name] = pipe
            print(f"  ✅ {name}: CV acc {mean_score:.4f} ± {std_score:.4f}")
        except Exception as e:
            print(f"  ❌ {name} failed: {e}")

    results_df = pd.DataFrame(results).sort_values("cv_mean_accuracy", ascending=False)
    results_df.to_csv("training_report.csv", index=False)
    print("📊 Saved training_report.csv")

    if results_df.empty:
        raise RuntimeError("No successful model trainings. Check data and feature dtypes.")

    best_name = results_df.iloc[0]["model"]
    best_score = float(results_df.iloc[0]["cv_mean_accuracy"])
    best_pipeline = fitted[best_name]
    best_pipeline.fit(X, y)

    joblib.dump(best_pipeline, "best_model_joblib.pkl")
    with open("best_model_pickle.pkl", "wb") as f:
        pickle.dump(best_pipeline, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open("model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"🏆 Best model: {best_name} (CV acc: {best_score:.4f})")
    print("✅ Training complete — model, metadata, and encoder saved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=str(DEFAULT_CSV),
                        help="Path to CSV. Default: C:/Project/Customer purchase/Data/customer_purchase_data.csv")
    args = parser.parse_args()
    main(args)
