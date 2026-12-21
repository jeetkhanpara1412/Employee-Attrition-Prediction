# %%
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# %%
models = {
    "Logistic Regression": joblib.load("../models/Logistic_Regression.pkl"),
    "Decision Tree": joblib.load("../models/Decision_Tree.pkl"),
    "Random Forest": joblib.load("../models/Random_Forest.pkl"),
    "KNN": joblib.load("../models/KNN.pkl"),
    "Naive Bayes": joblib.load("../models/Naive_Bayes.pkl"),
    "SVM": joblib.load("../models/SVM.pkl")
}

print("âœ… All models loaded successfully.")

# %%
joblib.load("../models/Random_Forest.pkl")

# %%
for name in models:
    print(name)

# %%
Age = 35
DailyRate = 800
DistanceFromHome = 5
Education = 3
EnvironmentSatisfaction = 4
HourlyRate = 70
JobInvolvement = 3
JobLevel = 2
JobSatisfaction = 4
MonthlyIncome = 6000
MonthlyRate = 15000
NumCompaniesWorked = 2
PercentSalaryHike = 15
PerformanceRating = 3
RelationshipSatisfaction = 4
StockOptionLevel = 1
TotalWorkingYears = 10
TrainingTimesLastYear = 3
WorkLifeBalance = 3
YearsAtCompany = 8
YearsInCurrentRole = 5
YearsSinceLastPromotion = 2
YearsWithCurrManager = 5

# %%
employee = pd.DataFrame([{
    "Age":35,
    "BusinessTravel":2,
    "DailyRate":800,
    "Department":1,
    "DistanceFromHome":5,
    "Education":3,
    "EducationField":2,
    "EmployeeCount":1,
    "EmployeeNumber":2000,
    "EnvironmentSatisfaction":4,
    "Gender":1,
    "HourlyRate":70,
    "JobInvolvement":3,
    "JobLevel":2,
    "JobRole":4,
    "JobSatisfaction":4,
    "MaritalStatus":1,
    "MonthlyIncome":6000,
    "MonthlyRate":15000,
    "NumCompaniesWorked":2,
    "Over18":1,
    "OverTime":0,
    "PercentSalaryHike":15,
    "PerformanceRating":3,
    "RelationshipSatisfaction":4,
    "StandardHours":80,
    "StockOptionLevel":1,
    "TotalWorkingYears":10,
    "TrainingTimesLastYear":3,
    "WorkLifeBalance":3,
    "YearsAtCompany":8,
    "YearsInCurrentRole":5,
    "YearsSinceLastPromotion":2,
    "YearsWithCurrManager":5
}])

# %%
for name, model in models.items():
    print(name, model.n_features_in_)

# %%
print(employee.shape)
print(employee.columns.tolist())

# %%
results = []

for name, model in models.items():

    prediction = model.predict(employee)[0]

    if prediction == 1:
        prediction = "Yes"
    else:
        prediction = "No"

    probability = None

    if hasattr(model, "predict_proba"):
        probability = round(model.predict_proba(employee)[0][1] * 100, 2)

    results.append([name, prediction, probability])

# %%
results_df = pd.DataFrame(
    results,
    columns=["Model","Prediction","Probability (%)"]
)

results_df

# %%
graph = results_df.dropna()

plt.figure(figsize=(10,5))

plt.bar(graph["Model"],graph["Probability (%)"])

plt.title("Employee Attrition Prediction")

plt.ylabel("Probability (%)")

plt.xticks(rotation=20)

plt.show()

# %%
best_model = models["Random Forest"]

prediction = best_model.predict(employee)[0]

print("="*50)

print("Random Forest Prediction")

print("="*50)

if prediction==1:
    print("Employee is likely to Leave")
else:
    print("Employee is likely to Stay")

# %%


# %%


