# %% [markdown]
# # Model Evaluation
#
# ## Overview
#
# In this notebook, we evaluate the performance of all trained Machine Learning models.
#
# We use different evaluation metrics to compare the models and determine which one performs best for predicting employee attrition.
#
# ## Evaluation Metrics
#
# - Accuracy
# - Precision
# - Recall
# - F1 Score
# - Confusion Matrix
# - Classification Report

# %%
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

# Load Dataset
df = pd.read_csv("../Employee_data_cleaned.csv")

# Features and Target
X = df.drop("Attrition", axis=1)
y = df["Attrition"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Scale
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# %%
# Logistic Regression
log_model = LogisticRegression()
log_model.fit(X_train, y_train)
log_pred = log_model.predict(X_test)

# Decision Tree
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)

# Random Forest
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

# KNN
knn_model = KNeighborsClassifier()
knn_model.fit(X_train, y_train)
knn_pred = knn_model.predict(X_test)

# Naive Bayes
nb_model = GaussianNB()
nb_model.fit(X_train, y_train)
nb_pred = nb_model.predict(X_test)

# SVM
svm_model = SVC()
svm_model.fit(X_train, y_train)
svm_pred = svm_model.predict(X_test)

# %% [markdown]
# ## Calculate Evaluation Metrics

# %%
models = {
    "Logistic Regression": log_pred,
    "Decision Tree": dt_pred,
    "Random Forest": rf_pred,
    "KNN": knn_pred,
    "Naive Bayes": nb_pred,
    "SVM": svm_pred
}

# %%
results = []

for model_name, prediction in models.items():

    accuracy = accuracy_score(y_test, prediction)
    precision = precision_score(y_test, prediction)
    recall = recall_score(y_test, prediction)
    f1 = f1_score(y_test, prediction)

    results.append([
        model_name,
        accuracy,
        precision,
        recall,
        f1
    ])

# %%
results_df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ]
)

results_df

# %% [markdown]
# ## Model Performance Comparison

# %%
results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

results_df

# %%
plt.figure(figsize=(10,6))

bars = plt.bar(
    results_df["Model"],
    results_df["Accuracy"]
)

plt.title("Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy")

plt.xticks(rotation=20)

plt.ylim(0.70,1.00)

for bar in bars:
    plt.text(
        bar.get_x()+bar.get_width()/2,
        bar.get_height(),
        f"{bar.get_height():.3f}",
        ha="center",
        va="bottom"
    )

plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.show()

# %%
plt.figure(figsize=(10,6))

plt.plot(
    results_df["Model"],
    results_df["Accuracy"],
    marker="o",
    linewidth=2
)

plt.title("Accuracy Comparison")

plt.xlabel("Models")

plt.ylabel("Accuracy")

plt.grid(True)

plt.xticks(rotation=20)

plt.show()

# %% [markdown]
# ## Confusion Matrix

# %%
best_model = RandomForestClassifier(random_state=42)

best_model.fit(X_train, y_train)

best_prediction = best_model.predict(X_test)

# %%
cm = confusion_matrix(
    y_test,
    best_prediction
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot()

plt.title("Random Forest Confusion Matrix")

plt.show()

# %% [markdown]
# ## Classification Report

# %%
print(classification_report(
    y_test,
    best_prediction
))

# %% [markdown]
# ## Precision Comparison

# %%
plt.figure(figsize=(10,6))

plt.bar(
    results_df["Model"],
    results_df["Precision"]
)

plt.title("Precision Comparison")

plt.ylabel("Precision")

plt.xticks(rotation=20)

plt.show()

# %% [markdown]
# ## Recall Comparison

# %%
plt.figure(figsize=(10,6))

plt.bar(
    results_df["Model"],
    results_df["Recall"]
)

plt.title("Recall Comparison")

plt.ylabel("Recall")

plt.xticks(rotation=20)

plt.show()

# %% [markdown]
# ## F1 Score Comparison

# %%
plt.figure(figsize=(10,6))

plt.bar(
    results_df["Model"],
    results_df["F1 Score"]
)

plt.title("F1 Score Comparison")

plt.ylabel("F1 Score")

plt.xticks(rotation=20)

plt.show()

# %%
results_df

# %% [markdown]
# # Summary
#
# In this notebook, we evaluated all classification models using multiple performance metrics.
#
# The following metrics were used:
#
# - Accuracy
# - Precision
# - Recall
# - F1 Score
# - Confusion Matrix
# - Classification Report
#
# The comparison helps identify the best-performing model for predicting employee attrition.
#
# Based on the evaluation, the model with the highest accuracy can be selected for deployment or further optimization.

# %%
best_prediction = rf_pred

# %%


