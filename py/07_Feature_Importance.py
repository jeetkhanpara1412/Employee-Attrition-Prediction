# %% [markdown]
# # Feature Importance
#
# ## Overview
#
# Feature Importance helps identify which employee attributes have the greatest influence on predicting employee attrition.
#
# Understanding important features enables HR departments to focus on the factors that most affect employee retention.
#
# ## Objectives
#
# - Train the Random Forest model
# - Extract feature importance
# - Rank all features
# - Visualize the most important features

# %%
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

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
# Train Random Forest

rf_model = RandomForestClassifier(random_state=42)

rf_model.fit(X_train, y_train)

print("Random Forest Model Trained Successfully")

# %% [markdown]
# ## Extract Feature Importance

# %%
importance = rf_model.feature_importances_

# %%
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

feature_importance.head()

# %%
feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

feature_importance

# %% [markdown]
# ## Top 10 Most Important Features

# %%
top10 = feature_importance.head(10)

top10

# %%
plt.figure(figsize=(10,6))

plt.barh(
    top10["Feature"],
    top10["Importance"]
)

plt.title("Top 10 Important Features")

plt.xlabel("Importance Score")

plt.ylabel("Features")

plt.gca().invert_yaxis()

plt.grid(axis="x", linestyle="--", alpha=0.5)

plt.show()

# %% [markdown]
# ## Feature Importance Ranking

# %%
plt.figure(figsize=(12,8))

plt.barh(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

plt.title("Feature Importance Ranking")

plt.xlabel("Importance Score")

plt.ylabel("Features")

plt.gca().invert_yaxis()

plt.grid(axis="x", linestyle="--", alpha=0.4)

plt.show()

# %%
feature_importance.reset_index(drop=True)

# %% [markdown]
# ## Top 5 Most Influential Features

# %%
feature_importance.head(5)

# %% [markdown]
# # Summary
#
# In this notebook, we analyzed feature importance using the Random Forest classifier.
#
# The analysis identified the employee attributes that contribute most to predicting attrition.
#
# These insights can help HR departments focus on improving employee satisfaction, retention, and workplace policies by prioritizing the most influential factors.

# %%


