# %% [markdown]
# # Employee Attrition Prediction using Machine Learning
#
# ## Project Overview
#
# Employee attrition is the process where employees leave an organization due to resignation, retirement, or termination. High employee attrition can increase hiring costs, reduce productivity, and affect business growth.
#
# This project uses Machine Learning to predict whether an employee is likely to leave the company based on employee-related information such as job satisfaction, monthly income, years at the company, overtime, and work experience.
#
# ---
#
# ## Objectives
#
# - Understand the HR dataset.
# - Clean and prepare the data.
# - Perform Exploratory Data Analysis (EDA).
# - Train Machine Learning classification models.
# - Compare model performance.
# - Predict employee attrition.
# - Generate HR business insights.
#
# ---
#
# ## Technology Stack
#
# - Python
# - Pandas
# - NumPy
# - Matplotlib
# - Scikit-learn
#
# ---
#
# ## Dataset
#
# Dataset: Employee_data.csv
#
# Target Variable:
# - Attrition

# %%
# Import required libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# %%
# Load dataset

df = pd.read_csv("../Employee_data.csv")

# Display first five rows
df.head()

# %%
# Dataset Shape

print("Rows :", df.shape[0])
print("Columns :", df.shape[1])

# %%
# Column Names

df.columns.tolist()

# %%
# Dataset Information

df.info()

# %%
# Summary Statistics

df.describe()

# %%
# Check Target Variable

df["Attrition"].value_counts()

# %%
# Target Variable Distribution

df["Attrition"].value_counts().plot(
    kind="bar",
    figsize=(6,4)
)

plt.title("Employee Attrition Distribution")
plt.xlabel("Attrition")
plt.ylabel("Number of Employees")
plt.show()

# %% [markdown]
# ## Observation
#
# - The dataset contains employee information.
# - The target variable is **Attrition**.
# - We will use this dataset to build a Machine Learning classification model.
# - In the next notebook, we will clean and prepare the data before model training.

# %%


