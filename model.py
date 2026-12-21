import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


class ChurnModel:
    def __init__(self, n_estimators=200, max_depth=8,
                 class_weight="balanced", random_state=42):
        self.rf_params = dict(n_estimators=n_estimators, max_depth=max_depth,
                              class_weight=class_weight, random_state=random_state)
        self.pipeline = None

    def _build_pipeline(self, X):
        cat_cols = X.select_dtypes(exclude="number").columns.tolist()
        prep = ColumnTransformer(
            [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)],
            remainder="passthrough",
        )
        return Pipeline([("prep", prep), ("rf", RandomForestClassifier(**self.rf_params))])

    def fit(self, X, y):
        self.pipeline = self._build_pipeline(X)
        self.pipeline.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)[:, 1]

    def evaluate(self, X, y) -> dict:
        pred = self.pipeline.predict(X)
        auc = roc_auc_score(y, self.predict_proba(X))
        print(classification_report(y, pred))
        print(confusion_matrix(y, pred))
        print(f"ROC-AUC: {auc:.4f}")
        return {"f1": f1_score(y, pred), "recall": recall_score(y, pred), "auc": auc}

    def save(self, path):
        joblib.dump(self.pipeline, path)

    @classmethod
    def load(cls, path):
        obj = cls()
        obj.pipeline = joblib.load(path)
        return obj