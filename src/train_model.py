import os
import pickle
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve
from sklearn.calibration import CalibratedClassifierCV

from xgboost import XGBClassifier

# FIXED IMPORT (adjust to your structure)
from preprocessing import load_and_engineer_features


# =========================================================
# FEATURE SET
# =========================================================
FEATURES = [
    "pay_0",
    "avg_payment_delay",
    "payment_volatility",
    "utilization_ratio",
    "debt_pressure",
    "bill_amt1",
    "repayment_reliability",
    "pay_amt1",
    "limit_bal"
]


# =========================================================
# TRAIN FUNCTION
# =========================================================
def train_bank_grade_model(db_path):

    # -----------------------------
    # 1. Load data
    # -----------------------------
    df = load_and_engineer_features(db_path)

    X = df[FEATURES]
    y = df["default_payment_next_month"]

    # -----------------------------
    # 2. Train/Test Split
    # -----------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # -----------------------------
    # 3. Handle class imbalance
    # -----------------------------
    scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])

    # -----------------------------
    # 4. XGBoost Model
    # -----------------------------
    model = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric="aucpr"
    )

    print("\n🚀 Training model...\n")
    model.fit(X_train, y_train)

    # -----------------------------
    # 5. Calibration (important for finance)
    # -----------------------------
    calibrated_model = CalibratedClassifierCV(
        estimator=model,
        method="isotonic",
        cv=3
    )

    calibrated_model.fit(X_train, y_train)

    y_proba_calibrated = calibrated_model.predict_proba(X_test)[:, 1]

    # -----------------------------
    # 6. Threshold optimization
    # -----------------------------
    precision, recall, thresholds = precision_recall_curve(y_test, y_proba_calibrated)

    f1_scores = (2 * precision * recall) / (precision + recall + 1e-9)

    best_idx = np.argmax(f1_scores[:-1])  # safe indexing
    best_threshold = thresholds[best_idx]

    print(f"\n🎯 Best Threshold Found: {best_threshold:.3f}")

    y_pred = (y_proba_calibrated >= best_threshold).astype(int)

    # -----------------------------
    # 7. Evaluation
    # -----------------------------
    print("\n================ MODEL EVALUATION ================\n")

    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    accuracy = (y_pred == y_test).mean()
    print(f"\nAccuracy: {accuracy:.2%}")

    # -----------------------------
    # 8. Feature Importance
    # -----------------------------
    importance_df = pd.DataFrame({
        "feature": X.columns,
        "importance": model.feature_importances_
    }).sort_values(by="importance", ascending=False)

    print("\nTop Features:")
    print(importance_df)

    # -----------------------------
    # 9. SAVE ARTIFACTS (ROOT models/)
    # -----------------------------
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MODELS_DIR = os.path.join(BASE_DIR, "models")

    os.makedirs(MODELS_DIR, exist_ok=True)

    model_path = os.path.join(MODELS_DIR, "risk_model_bank_grade.pkl")
    calib_path = os.path.join(MODELS_DIR, "risk_model_calibrated.pkl")
    threshold_path = os.path.join(MODELS_DIR, "best_threshold.txt")

    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    with open(calib_path, "wb") as f:
        pickle.dump(calibrated_model, f)

    with open(threshold_path, "w") as f:
        f.write(str(best_threshold))

    print(f"\n💾 Model saved to: {model_path}")
    print(f"💾 Calibrated model saved to: {calib_path}")
    print(f"💾 Threshold saved to: {threshold_path}")

    return model, calibrated_model, best_threshold


# =========================================================
# RUN SCRIPT
# =========================================================
if __name__ == "__main__":

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DB_FILE = os.path.join(BASE_DIR, "data", "lender.db")

    train_bank_grade_model(DB_FILE)