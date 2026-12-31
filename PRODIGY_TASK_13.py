
# PRODIGY INFOTECH - TASK 03
# Customer Purchase Prediction using Decision Tree

# 1. Import required libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 2. Load the dataset

folder = Path(__file__).resolve().parent
file_path = folder / "bank-full.csv"

if not file_path.exists():
    raise FileNotFoundError(
        "bank-full.csv not found. Keep it in the same folder as task03.py"
    )

df = pd.read_csv(file_path, sep=None, engine="python")

print("\nDATASET LOADED SUCCESSFULLY")
print(df.head())

# 3. Explore the dataset

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Description:")
print(df.describe(include="all"))

# 4. Data visualization

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="y")
plt.title("Customer Purchase Distribution")
plt.xlabel("Purchase")
plt.ylabel("Number of Customers")
plt.savefig(folder / "purchase_distribution.png")
plt.show()

# 5. Prepare features and target

X = df.drop("y", axis=1)
y = df["y"]

# Identify numerical and categorical columns

numeric_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

# 6. Encode categorical data

preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numeric_columns),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical_columns)
    ]
)

# 7. Split the dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)

# 8. Build the Decision Tree model

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(
        criterion="gini",
        max_depth=5,
        random_state=42,
        class_weight="balanced"
    ))
])

# 9. Train the model

model.fit(X_train, y_train)

print("\nMODEL TRAINED SUCCESSFULLY")

# 10. Make predictions

y_pred = model.predict(X_test)

print("\nPredicted Results:")
print(y_pred[:20])

# 11. Evaluate the model

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 12. Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No", "Yes"],
    yticklabels=["No", "Yes"]
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig(folder / "confusion_matrix.png")
plt.show()

# 13. Visualize the Decision Tree

trained_preprocessor = model.named_steps["preprocessor"]
trained_classifier = model.named_steps["classifier"]

feature_names = trained_preprocessor.get_feature_names_out()

plt.figure(figsize=(24, 12))

plot_tree(
    trained_classifier,
    feature_names=feature_names,
    class_names=["No", "Yes"],
    filled=True,
    rounded=True,
    fontsize=7
)

plt.title("Customer Purchase Prediction - Decision Tree")
plt.savefig(folder / "decision_tree.png")
plt.show()

# 14. Feature Importance

importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": trained_classifier.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
).head(10)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Important Features")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.tight_layout()
plt.savefig(folder / "feature_importance.png")
plt.show()

print("\nTASK 03 COMPLETED SUCCESSFULLY!")
