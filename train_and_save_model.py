import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Load dataset
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

# ✅ Select only 3 features for training
X = X[["mean radius", "mean texture", "mean smoothness"]]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Pipeline: scaling + logistic regression
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("logreg", LogisticRegression(max_iter=10000))
])

# Train model
pipeline.fit(X_train, y_train)

# Save trained model
joblib.dump(pipeline, "breast_cancer_model.pkl")
print("✅ Model trained on 3 features and saved as breast_cancer_model.pkl")
