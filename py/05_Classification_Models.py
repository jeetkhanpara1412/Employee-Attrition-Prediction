# %% [markdown]
# # Classification Models
#
# ## Overview
#
# In this notebook, we train different Machine Learning classification models to predict employee attrition.
#
# The models will learn patterns from employee data and predict whether an employee is likely to leave the company.
#
# ## Objectives
#
# - Load the cleaned dataset
# - Split the dataset into training and testing sets
# - Scale the features
# - Train multiple classification models
# - Make predictions

# %%
# Import Libraries

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# %%
# Classification Models

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

# %%
# Load Dataset

df = pd.read_csv("../Employee_data_cleaned.csv")

df.head()

# %%
# Features and Target

X = df.drop("Attrition", axis=1)

y = df["Attrition"]

# %%
# Train Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# %%
# Feature Scaling

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# %%
import joblib
import os

os.makedirs("../models", exist_ok=True)

joblib.dump(scaler, "../models/scaler.pkl")

print("âœ… Scaler saved successfully!")

# %% [markdown]
# ## Logistic Regression
#
# Logistic Regression is one of the most commonly used algorithms for binary classification problems.

# %%
log_model = LogisticRegression()

log_model.fit(X_train, y_train)

log_pred = log_model.predict(X_test)

print("Logistic Regression Model Trained Successfully")

# %% [markdown]
# ## Decision Tree
#
# Decision Tree classifies data using a tree-like structure of decisions.

# %%
dt_model = DecisionTreeClassifier(random_state=42)

dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)

print("Decision Tree Model Trained Successfully")

# %% [markdown]
# ## Random Forest
#
# Random Forest combines multiple decision trees to improve prediction accuracy.

# %%
rf_model = RandomForestClassifier(random_state=42)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

print("Random Forest Model Trained Successfully")

# %% [markdown]
# ## K-Nearest Neighbors (KNN)
#
# KNN predicts the class based on the nearest neighboring data points.

# %%
knn_model = KNeighborsClassifier()

knn_model.fit(X_train, y_train)

knn_pred = knn_model.predict(X_test)

print("KNN Model Trained Successfully")

# %% [markdown]
# ## Gaussian Naive Bayes
#
# Naive Bayes is a probability-based classification algorithm.

# %%
nb_model = GaussianNB()

nb_model.fit(X_train, y_train)

nb_pred = nb_model.predict(X_test)

print("Naive Bayes Model Trained Successfully")

# %% [markdown]
# ## Support Vector Machine (SVM)
#
# SVM finds the best decision boundary to separate different classes.

# %%
svm_model = SVC()

svm_model.fit(X_train, y_train)

svm_pred = svm_model.predict(X_test)

print("SVM Model Trained Successfully")

# %%
print("Logistic Regression Prediction")

print(log_pred[:10])

# %%
print("Decision Tree Prediction")

print(dt_pred[:10])

# %%
print("KNN Prediction")

print(knn_pred[:10])

# %%
print("Naive Bayes Prediction")

print(nb_pred[:10])

# %%
print("SVM Prediction")

print(svm_pred[:10])

# %% [markdown]
# # Summary
#
# In this notebook, we successfully trained multiple Machine Learning classification models.
#
# The trained models are:
#
# - Logistic Regression
# - Decision Tree
# - Random Forest
# - K-Nearest Neighbors (KNN)
# - Gaussian Naive Bayes
# - Support Vector Machine (SVM)
#
# Each model generated predictions for employee attrition.
#
# In the next notebook, we will evaluate these models using performance metrics such as:
#
# - Accuracy
# - Precision
# - Recall
# - F1 Score
# - Confusion Matrix
# - Classification Report

# %%
from sklearn.metrics import accuracy_score

# %%
# Calculate Accuracy

log_acc = accuracy_score(y_test, log_pred)
dt_acc = accuracy_score(y_test, dt_pred)
rf_acc = accuracy_score(y_test, rf_pred)
knn_acc = accuracy_score(y_test, knn_pred)
nb_acc = accuracy_score(y_test, nb_pred)
svm_acc = accuracy_score(y_test, svm_pred)

# %%
models = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "KNN",
    "Naive Bayes",
    "SVM"
]

accuracy = [
    log_acc,
    dt_acc,
    rf_acc,
    knn_acc,
    nb_acc,
    svm_acc
]

# %%
import matplotlib.pyplot as plt

plt.figure(figsize=(10,6))

bars = plt.bar(models, accuracy)

plt.title("Model Accuracy Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy")

plt.ylim(0.70, 1.00)

# Show accuracy values on bars
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width()/2,
        height,
        f"{height:.3f}",
        ha='center',
        va='bottom'
    )

plt.xticks(rotation=20)

plt.grid(axis='y', linestyle='--', alpha=0.5)

plt.show()

# %%
results = pd.DataFrame({
    "Model": models,
    "Accuracy": accuracy
})

results = results.sort_values(by="Accuracy", ascending=False)

results

# %%
import os
import joblib

# Create models folder
os.makedirs("../models", exist_ok=True)

# Dictionary of trained models
models = {
    "Logistic_Regression": log_model,
    "Decision_Tree": dt_model,
    "Random_Forest": rf_model,
    "KNN": knn_model,
    "Naive_Bayes": nb_model,
    "SVM": svm_model
}

# %%
# Save all trained models
for model_name, model in models.items():
    file_path = f"../models/{model_name}.pkl"
    joblib.dump(model, file_path)
    print(f"âœ… Saved: {file_path}")

print("\nðŸŽ‰ All models saved successfully!")

# %%


# %%


# %%


