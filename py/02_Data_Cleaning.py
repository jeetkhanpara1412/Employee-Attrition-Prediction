# %% [markdown]
# # Data Cleaning & Preprocessing
#
# ## Overview
#
# Before building a Machine Learning model, the dataset must be cleaned and prepared.
#
# Data cleaning improves data quality and helps machine learning models achieve better performance.
#
# ## Objectives
#
# - Load the dataset
# - Check dataset shape
# - Check data types
# - Check missing values
# - Check duplicate records
# - Encode categorical columns
# - Prepare clean data for EDA and Machine Learning

# %%
# Import Libraries

import pandas as pd
import numpy as np

# %%
# Load Dataset

df = pd.read_csv("../Employee_data.csv")

# Display first 5 rows
df.head()

# %%
# Dataset Shape

print("Rows :", df.shape[0])
print("Columns :", df.shape[1])

# %%
# Dataset Information

df.info()

# %%
# Check Missing Values

df.isnull().sum()

# %%
# Total Missing Values

print("Total Missing Values :", df.isnull().sum().sum())

# %%
# Check Duplicate Records

print("Duplicate Rows :", df.duplicated().sum())

# %%
# Remove Duplicate Rows (if any)

df = df.drop_duplicates()

print("Dataset Shape :", df.shape)

# %%
# Display Unique Values of Categorical Columns

for column in categorical_columns:
    print(column)
    print(df[column].unique())
    print("-"*40)

# %%
# Import Label Encoder

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

# %%
# Encode Categorical Columns

for column in categorical_columns:
    df[column] = le.fit_transform(df[column])

df.head()

# %%
# Check Data Types Again

df.info()

# %%
# Save Clean Dataset

df.to_csv("../Employee_data_cleaned.csv", index=False)

print("Clean dataset saved successfully.")

# %%
import seaborn as sns
import matplotlib.pyplot as plt
plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# %% [markdown]
# # Summary
#
# In this notebook, we:
#
# - Loaded the employee dataset
# - Checked dataset dimensions
# - Verified data types
# - Checked missing values
# - Removed duplicate records
# - Encoded categorical features using LabelEncoder
# - Saved the cleaned dataset
#
# The cleaned dataset will be used in the next notebook for Exploratory Data Analysis (EDA).

# %%


# %%


