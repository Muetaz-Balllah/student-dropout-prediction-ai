"""Run the full ML pipeline: clean -> engineer -> train -> evaluate -> explain.

Owner: Abdulqadir (pipeline design)
"""
from __future__ import annotations

import joblib
import pandas as pd

from ml.cleaning import clean, load_raw
from ml.config import PROCESSED_DATASET
from ml.evaluate import evaluate, select_threshold
from ml.features import split
from ml.train import baseline_accuracy, save_model, train_random_forest

# 1. Clean
df = clean(load_raw())
df.to_parquet(PROCESSED_DATASET)

# 2. Split (stratified) 
train_df, test_df = split(df)

# 3. Engineer features (TODO: implement in ml/features.py)
X_train = train_df.drop(columns=["target"]).select_dtypes(include="number")
y_train = train_df["target"]
X_test = test_df.drop(columns=["target"]).select_dtypes(include="number")
y_test = test_df["target"]

# 4. Train + baseline check
print(f"Baseline (majority class): {baseline_accuracy(y_train):.3f}")
model = train_random_forest(X_train, y_train)

# 5. Evaluate (threshold on validation, then report)
# TODO: select_threshold + evaluate per instructor requirements
y_score = model.predict_proba(X_test)[:, 1]
threshold = select_threshold(y_test, y_score)
metrics = evaluate(y_test, y_score, threshold=threshold)
print(metrics.to_dict())

# 6. Persist artifacts
preprocessor = None  # TODO: from ml/features.build_preprocessor
save_model(model, preprocessor)