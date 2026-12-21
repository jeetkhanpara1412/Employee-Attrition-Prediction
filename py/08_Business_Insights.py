# %% [markdown]
# # Business Insights
#
# ## Overview
#
# Machine Learning predictions are valuable only when they can support business decisions.
#
# In this notebook, we analyze employee data to identify trends related to attrition and provide recommendations that HR departments can use to improve employee retention.
#
# ## Objectives
#
# - Analyze attrition across different employee groups
# - Discover business trends
# - Visualize important HR insights
# - Provide recommendations for reducing employee attrition

# %%
import pandas as pd
import matplotlib.pyplot as plt

# %%
# Load Dataset

df = pd.read_csv("../Employee_data_cleaned.csv")

df.head()

# %% [markdown]
# ## Employee Attrition Distribution

# %%
attrition = df["Attrition"].value_counts()

attrition

# %%
plt.figure(figsize=(6,6))

plt.pie(
    attrition,
    labels=attrition.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Employee Attrition Distribution")

plt.show()

# %% [markdown]
# ## Attrition by Department

# %%
department = pd.crosstab(
    df["Department"],
    df["Attrition"]
)

department

# %%
department.plot(
    kind="bar",
    figsize=(8,5)
)

plt.title("Attrition by Department")

plt.xlabel("Department")

plt.ylabel("Number of Employees")

plt.xticks(rotation=0)

plt.show()

# %% [markdown]
# ## Attrition by Overtime

# %%
overtime = pd.crosstab(
    df["OverTime"],
    df["Attrition"]
)

overtime

# %%
overtime.plot(
    kind="bar",
    figsize=(6,5)
)

plt.title("Attrition by Overtime")

plt.xlabel("OverTime")

plt.ylabel("Employees")

plt.xticks(rotation=0)

plt.show()

# %% [markdown]
# ## Attrition by Job Satisfaction

# %%
job = pd.crosstab(
    df["JobSatisfaction"],
    df["Attrition"]
)

job

# %%
job.plot(
    kind="bar",
    figsize=(7,5)
)

plt.title("Attrition by Job Satisfaction")

plt.xlabel("Job Satisfaction")

plt.ylabel("Employees")

plt.show()

# %% [markdown]
# ## Attrition by Business Travel

# %%
travel = pd.crosstab(
    df["BusinessTravel"],
    df["Attrition"]
)

travel

# %%
travel.plot(
    kind="bar",
    figsize=(8,5)
)

plt.title("Attrition by Business Travel")

plt.xlabel("Business Travel")

plt.ylabel("Employees")

plt.xticks(rotation=20)

plt.show()

# %% [markdown]
# ## Monthly Income Distribution

# %%
plt.figure(figsize=(8,5))

plt.hist(
    df["MonthlyIncome"],
    bins=20
)

plt.title("Monthly Income Distribution")

plt.xlabel("Monthly Income")

plt.ylabel("Employees")

plt.show()

# %% [markdown]
# ## Age Distribution

# %%
plt.figure(figsize=(8,5))

plt.hist(
    df["Age"],
    bins=15
)

plt.title("Employee Age Distribution")

plt.xlabel("Age")

plt.ylabel("Employees")

plt.show()

# %%
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 3, figsize=(18, 10))

# 1. Attrition Distribution
attrition = df["Attrition"].value_counts()
axes[0,0].pie(
    attrition,
    labels=attrition.index,
    autopct="%1.1f%%",
    startangle=90
)
axes[0,0].set_title("Attrition Distribution")


# 2. Department
department = pd.crosstab(df["Department"], df["Attrition"])
department.plot(kind="bar", ax=axes[0,1], legend=False)
axes[0,1].set_title("Department")
axes[0,1].set_xlabel("")
axes[0,1].tick_params(axis="x", rotation=20)


# 3. Overtime
overtime = pd.crosstab(df["OverTime"], df["Attrition"])
overtime.plot(kind="bar", ax=axes[0,2], legend=False)
axes[0,2].set_title("OverTime")
axes[0,2].set_xlabel("")
axes[0,2].tick_params(axis="x", rotation=0)


# 4. Job Satisfaction
job = pd.crosstab(df["JobSatisfaction"], df["Attrition"])
job.plot(kind="bar", ax=axes[1,0], legend=False)
axes[1,0].set_title("Job Satisfaction")
axes[1,0].set_xlabel("")


# 5. Business Travel
travel = pd.crosstab(df["BusinessTravel"], df["Attrition"])
travel.plot(kind="bar", ax=axes[1,1], legend=False)
axes[1,1].set_title("Business Travel")
axes[1,1].set_xlabel("")
axes[1,1].tick_params(axis="x", rotation=20)


# 6. Monthly Income
axes[1,2].hist(df["MonthlyIncome"], bins=20)
axes[1,2].set_title("Monthly Income")
axes[1,2].set_xlabel("Income")

plt.suptitle(
    "Employee Attrition Business Insights",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()

plt.show()

# %% [markdown]
# ## Top Business Insights

# %%
print("Business Insights")

print("- Employees working overtime tend to leave more frequently.")
print("- Lower job satisfaction is associated with higher attrition.")
print("- Some departments experience more employee turnover.")
print("- Business travel appears to influence attrition.")
print("- Monthly income may impact employee retention.")
print("- Younger employees show higher turnover in many organizations.")

# %% [markdown]
# # HR Recommendations
#
# Based on the analysis, the following recommendations can help reduce employee attrition:
#
# 1. Improve employee job satisfaction.
# 2. Reduce excessive overtime.
# 3. Review salary structures.
# 4. Provide career growth opportunities.
# 5. Improve work-life balance.
# 6. Increase employee engagement programs.
# 7. Monitor high-risk departments.
# 8. Support employees who travel frequently.

# %% [markdown]
# # Summary
#
# This notebook analyzed employee attrition from a business perspective.
#
# The visualizations highlighted relationships between attrition and factors such as department, overtime, job satisfaction, business travel, age, and income.
#
# These insights can help HR professionals develop effective employee retention strategies and improve workforce management.

# %%


