# %% [markdown]
# # Exploratory Data Analysis (EDA)
#
# ## Overview
#
# Exploratory Data Analysis (EDA) is the process of understanding the dataset through statistics and visualizations.
#
# The goal is to identify patterns, trends, relationships, and important factors affecting employee attrition.
#
# ## Objectives
#
# - Understand employee distribution
# - Analyze the target variable
# - Study important employee features
# - Visualize relationships between variables
# - Identify factors influencing employee attrition

# %%
# Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# %%
# Load Clean Dataset

df = pd.read_csv("../Employee_data_cleaned.csv")

# Display first five rows
df.head()

# %%
# Dataset Shape

print("Rows :", df.shape[0])
print("Columns :", df.shape[1])

# %%
# Summary Statistics

df.describe()

# %%
import seaborn as sns

sns.heatmap(df.isnull())
plt.title("Missing Values")

# %% [markdown]
# ## Employee Attrition Distribution
#
# Let's see how many employees stayed and how many left the company.

# %%
df["Attrition"].value_counts()

# %%
df["Attrition"].value_counts().plot(
    kind="bar",
    figsize=(6,4)
)

plt.title("Employee Attrition")
plt.xlabel("Attrition")
plt.ylabel("Employees")
plt.show()

# %% [markdown]
# ### Observation
#
# This chart shows the number of employees who left and stayed in the company.

# %%
plt.figure(figsize=(7,4))

plt.hist(df["Age"], bins=10)

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Employees")

plt.show()

# %% [markdown]
# ### Observation
#
# Most employees belong to the middle-age group.

# %%
plt.figure(figsize=(7,4))

plt.hist(df["MonthlyIncome"], bins=15)

plt.title("Monthly Income Distribution")
plt.xlabel("Monthly Income")
plt.ylabel("Employees")

plt.show()

# %% [markdown]
# ### Observation
#
# Monthly income varies significantly among employees.

# %%
df["JobSatisfaction"].value_counts().plot(
    kind="bar",
    figsize=(6,4)
)

plt.title("Job Satisfaction")
plt.xlabel("Satisfaction Level")
plt.ylabel("Employees")

plt.show()

# %% [markdown]
# ### Observation
#
# Job satisfaction levels help understand employee engagement.

# %%
df["WorkLifeBalance"].value_counts().plot(
    kind="bar",
    figsize=(6,4)
)

plt.title("Work Life Balance")
plt.xlabel("Rating")
plt.ylabel("Employees")

plt.show()

# %% [markdown]
# ### Observation
#
# Employees with better work-life balance are generally more satisfied.

# %%
plt.figure(figsize=(7,4))

plt.hist(df["YearsAtCompany"], bins=10)

plt.title("Years At Company")
plt.xlabel("Years")
plt.ylabel("Employees")

plt.show()

# %% [markdown]
# ### Observation
#
# Most employees have fewer years of experience within the company.

# %%
df["OverTime"].value_counts().plot(
    kind="bar",
    figsize=(6,4)
)

plt.title("OverTime")
plt.xlabel("OverTime")
plt.ylabel("Employees")

plt.show()

# %% [markdown]
# ### Observation
#
# Employees working overtime may have a higher chance of leaving the company.

# %%
plt.figure(figsize=(12,8))

correlation = df.corr()

plt.imshow(correlation, cmap="coolwarm")

plt.colorbar()

plt.title("Correlation Matrix")

plt.show()

# %% [markdown]
# ### Observation
#
# The correlation matrix helps identify relationships between employee features.

# %%
corr = df.corr()["Attrition"].sort_values(ascending=False)

corr.head(10)

# %% [markdown]
# # Summary
#
# In this notebook we performed Exploratory Data Analysis (EDA).
#
# We explored:
#
# - Employee Attrition
# - Age Distribution
# - Monthly Income
# - Job Satisfaction
# - Work-Life Balance
# - Years at Company
# - Overtime
# - Correlation Matrix
#
# These insights help understand the factors affecting employee attrition and prepare the data for feature engineering and machine learning models.
#
# The next notebook will focus on **Feature Engineering**.

# %%


