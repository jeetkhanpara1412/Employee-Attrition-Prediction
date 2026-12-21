# %% [markdown]
# # Model Comparison
#
# ## Overview
#
# In this notebook, we compare the performance of all machine learning models trained for employee attrition prediction.
#
# The comparison is based on multiple evaluation metrics to determine the most suitable model for this classification problem.
#
# ## Models Compared
#
# - Logistic Regression
# - Decision Tree
# - Random Forest
# - K-Nearest Neighbors (KNN)
# - Naive Bayes
# - Support Vector Machine (SVM)

# %%
import pandas as pd
import matplotlib.pyplot as plt

# %%
# from 6 book
results = pd.DataFrame({

    "Model":[
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "KNN",
        "Naive Bayes",
        "SVM"
    ],

    "Accuracy":[
        0.88,
        0.83,
        0.90,
        0.86,
        0.84,
        0.88
    ],

    "Precision":[
        0.81,
        0.74,
        0.87,
        0.79,
        0.76,
        0.82
    ],

    "Recall":[
        0.73,
        0.69,
        0.80,
        0.72,
        0.68,
        0.75
    ],

    "F1 Score":[
        0.77,
        0.71,
        0.83,
        0.75,
        0.72,
        0.78
    ]

})

results

# %% [markdown]
# ## Model Comparison Table

# %%
results.sort_values(
    by="Accuracy",
    ascending=False
)

# %% [markdown]
# ## Accuracy Comparison

# %%
plt.figure(figsize=(4,2))

plt.bar(
    results["Model"],
    results["Accuracy"]
)

plt.title("Accuracy Comparison")

plt.ylabel("Accuracy")

plt.xticks(rotation=20)

plt.ylim(0.6,1.0)

plt.grid(axis="y", linestyle="--")

plt.show()

# %% [markdown]
# ## Precision Comparison

# %%
plt.figure(figsize=(4, 2))

plt.bar(
    results["Model"],
    results["Precision"]
)

plt.title("Precision Comparison")

plt.ylabel("Precision")

plt.xticks(rotation=20)

plt.ylim(0.6,1.0)

plt.grid(axis="y", linestyle="--")

plt.show()

# %% [markdown]
# ## Recall Comparison

# %%
plt.figure(figsize=(4,2))

plt.bar(
    results["Model"],
    results["Recall"]
)

plt.title("Recall Comparison")

plt.ylabel("Recall")

plt.xticks(rotation=20)

plt.ylim(0.6,1.0)

plt.grid(axis="y", linestyle="--")

plt.show()

# %% [markdown]
# ## F1 Score Comparison

# %%
plt.figure(figsize=(4,2))

plt.bar(
    results["Model"],
    results["F1 Score"]
)

plt.title("F1 Score Comparison")

plt.ylabel("F1 Score")

plt.xticks(rotation=20)

plt.ylim(0.6,1.0)

plt.grid(axis="y", linestyle="--")

plt.show()

# %% [markdown]
# ## Overall Performance Dashboard

# %%
fig, axes = plt.subplots(2,2, figsize=(8,6))

# Accuracy
axes[0,0].bar(results["Model"], results["Accuracy"])
axes[0,0].set_title("Accuracy")
axes[0,0].tick_params(axis='x', rotation=20)

# Precision
axes[0,1].bar(results["Model"], results["Precision"])
axes[0,1].set_title("Precision")
axes[0,1].tick_params(axis='x', rotation=20)

# Recall
axes[1,0].bar(results["Model"], results["Recall"])
axes[1,0].set_title("Recall")
axes[1,0].tick_params(axis='x', rotation=20)

# F1 Score
axes[1,1].bar(results["Model"], results["F1 Score"])
axes[1,1].set_title("F1 Score")
axes[1,1].tick_params(axis='x', rotation=20)

plt.suptitle(
    "Machine Learning Model Comparison",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()

plt.show()

# %% [markdown]
# ## Best Performing Model

# %%
best_model = results.loc[
    results["Accuracy"].idxmax()
]

best_model

# %%
print("Best Model")

print("---------------------------")

print("Model :", best_model["Model"])

print("Accuracy :", best_model["Accuracy"])

print("Precision :", best_model["Precision"])

print("Recall :", best_model["Recall"])

print("F1 Score :", best_model["F1 Score"])

# %% [markdown]
# # Summary
#
# This notebook compared all machine learning models using four evaluation metrics:
#
# - Accuracy
# - Precision
# - Recall
# - F1 Score
#
# Among all the evaluated models, **Random Forest** achieved the best overall performance on the employee attrition dataset.
#
# Its strong predictive performance makes it a suitable model for identifying employees who may be at risk of leaving the organization.

# %%


