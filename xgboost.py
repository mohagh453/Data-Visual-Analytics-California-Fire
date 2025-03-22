import xgboost as xgb
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from Clean_up import Data_load
import numpy as np
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt

if __name__ == "__main__":
    # Load and process data
    df_label, df_feature = Data_load()
    print(df_label.value_counts())
    num_classes = 5
    df_label_np = df_label.values
    df_feature_np = df_feature.values


    # Train/val/test split
    train_features, test_features, train_labels, test_labels = train_test_split(
        df_feature_np, df_label_np, test_size=0.1, random_state=42)
    train_features, val_features, train_labels, val_labels = train_test_split(
        train_features, train_labels, test_size=0.1, random_state=42)

    y_train = train_labels.squeeze()  # Converts to 1D array
    y_test = test_labels.squeeze()  # Converts to 1D array

    # Model training with XGBoost

    model_xgb = xgb.XGBClassifier(objective='multi:softmax', num_class=num_classes)
    model_xgb.fit(train_features, y_train)

    # XGBoost Prediction
    y_pred_xgb = model_xgb.predict(test_features)

    # Evaluate XGBoost
    print("\n=== Detailed Classification Report ===")
    print(classification_report(
        y_test,
        y_pred_xgb,
        target_names=[f'Damage Level {cls}' for cls in np.unique(y_train)],
        digits=4
    ))

    # Feature Importance
    feature_importances = model_xgb.feature_importances_

    # Create a sorted list of feature importances
    feature_importance_ranked = sorted(zip(df_feature.columns, feature_importances), key=lambda x: x[1], reverse=True)

    # Print ranked feature importances
    print("\n=== Ranked Feature Importances ===")
    for feature, importance in feature_importance_ranked:
        print(f"{feature}: {importance:.4f}")