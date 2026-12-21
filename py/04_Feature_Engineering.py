# %% [markdown]
# # Feature Engineering
#
# ## Overview
#
# Feature Engineering is the process of preparing data for Machine Learning.
#
# In this notebook we will:
#
# - Load the cleaned dataset
# - Separate features and target variable
# - Split the dataset into training and testing sets
# - Scale numerical features
# - Prepare the data for machine learning models

# %%
# Import Libraries

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# %%
# Load Clean Dataset

df = pd.read_csv("../Employee_data_cleaned.csv")

df.head()

# %%
# Dataset Shape

print("Rows :", df.shape[0])
print("Columns :", df.shape[1])

# %%
# Display Column Names

df.columns.tolist()

# %% [markdown]
# ## Select Features and Target Variable
#
# The target variable is **Attrition**.
#
# All remaining columns will be used as input features.

# %%
# Features (X)

X = df.drop("Attrition", axis=1)

# Target (y)

y = df["Attrition"]

# %%
# Feature Shape

print("X Shape :", X.shape)
print("y Shape :", y.shape)

# %%
# Display Features

X.head()

# %%
# Display Target

y.head()

# %% [markdown]
# ## Split Dataset
#
# The dataset is divided into:
#
# - 80% Training Data
# - 20% Testing Data
#
# Training data is used to train the model.
#
# Testing data is used to evaluate the model.

# %%
# Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# %%
print("Training Features :", X_train.shape)
print("Testing Features :", X_test.shape)

print("Training Target :", y_train.shape)
print("Testing Target :", y_test.shape)

# %% [markdown]
# ## Feature Scaling
#
# Machine Learning algorithms perform better when numerical features are on a similar scale.
#
# StandardScaler standardizes the data using mean and standard deviation.

# %%
# Create StandardScaler

scaler = StandardScaler()

# %%
# Scale Training Data

X_train = scaler.fit_transform(X_train)

# %%
# Scale Testing Data

X_test = scaler.transform(X_test)

# %%
# Display Training Data Shape

print(X_train.shape)

# %%
# Display Testing Data Shape

print(X_test.shape)

# %%
# Check Target Distribution

print(y_train.value_counts())

# %%
print(y_test.value_counts())

# %% [markdown]
# # Summary
#
# In this notebook we completed Feature Engineering.
#
# We:
#
# - Loaded the cleaned dataset
# - Selected features and target variable
# - Split the dataset into training and testing sets
# - Applied StandardScaler to numerical features
# - Prepared the dataset for Machine Learning
#
# The processed data is now ready for training classification models.

# %%


