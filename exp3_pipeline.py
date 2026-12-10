
import os
import joblib
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


class DataPipeline:

    def __init__(self, artifact_dir="artifacts"):
        self.artifact_dir = artifact_dir
        self.scaler = StandardScaler()
        self.model = RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
        os.makedirs(artifact_dir, exist_ok=True)

    def extract(self):
        data = load_iris(as_frame=True)
        df = data.frame
        print("[EXTRACT] Dataset loaded:", df.shape)
        return df

    def validate(self, df):
        missing = int(df.isnull().sum().sum())
        assert missing == 0, "Missing values detected!"
        assert "target" in df.columns, "Target column missing!"
        print("[VALIDATE] No missing values. Target present.")
        return df

    def transform(self, df):
        X = df.drop(columns=["target"])
        y = df["target"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        self.X_test = self.scaler.fit(X_train).transform(X_test)
        self.X_train = self.scaler.transform(X_train)
        self.y_test = y_test
        self.y_train = y_train

        print("[TRANSFORM] Standard scaling completed.")
        return self.X_train, self.y_train

    def train(self, X, y):
        self.model.fit(X, y)
        y_pred = self.model.predict(self.X_test)

        acc = accuracy_score(self.y_test, y_pred)

        print("[TRAIN] Model training completed.")
        print("Accuracy:", round(acc, 3))
        print("Classification Report:")
        print(classification_report(self.y_test, y_pred))

    def persist(self):
        model_path = os.path.join(self.artifact_dir, "model.pkl")
        scaler_path = os.path.join(self.artifact_dir, "scaler.pkl")

        joblib.dump(self.model, model_path)
        joblib.dump(self.scaler, scaler_path)

        print("[PERSIST] Model saved:", model_path)
        print("[PERSIST] Scaler saved:", scaler_path)

    def run(self):
        print("=== Automated Pipeline Started ===")

        df = self.extract()
        df = self.validate(df)

        X, y = self.transform(df)
        self.train(X, y)
        self.persist()

        print("=== Pipeline Completed Successfully ===")


if __name__ == "__main__":
    pipeline = DataPipeline()
    pipeline.run()

    print("\n=== Testing Saved Model ===")

    model = joblib.load("artifacts/model.pkl")
    scaler = joblib.load("artifacts/scaler.pkl")

    new_data = [[5.1, 3.5, 1.4, 0.2]]
    scaled_data = scaler.transform(new_data)
    prediction = model.predict(scaled_data)

    print("Predicted Flower Class:", prediction[0])
    print("=== Prediction Completed ===")
