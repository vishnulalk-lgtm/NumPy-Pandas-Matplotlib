
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Create output folder
os.makedirs("reports", exist_ok=True)

# ==================================
# PART 1: NUMPY
# ==================================

print("\n========== NUMPY ANALYSIS ==========")

marks = np.array([
    [85, 90, 78],
    [70, 75, 80],
    [95, 88, 92],
    [60, 65, 72]
])

print("Marks Array:\n", marks)
print("Shape:", marks.shape)

# Average of each student
student_avg = np.mean(marks, axis=1)
print("Student averages:", student_avg)

# Average of each subject
subject_avg = np.mean(marks, axis=0)
print("Subject averages:", subject_avg)

# Add 5 grace marks using broadcasting
grace_marks = marks + 5
print("Marks after grace marks:\n", grace_marks)

# Weighted scores
weights = np.array([0.3, 0.3, 0.4])
weighted_scores = np.dot(marks, weights)

print("Weighted scores:", weighted_scores)


# ==================================
# PART 2: PANDAS
# ==================================

print("\n========== PANDAS ANALYSIS ==========")

employees = pd.read_csv("data/employees.csv")

print("\nData Information:")
employees.info()

print("\nStatistical Description:")
print(employees.describe())

# loc example
print("\nUsing loc:")
print(employees.loc[0:2, ["name", "salary"]])

# iloc example
print("\nUsing iloc:")
print(employees.iloc[0:3, 0:3])

# Filtering
print("\nIT Employees:")
print(employees[employees["department"] == "IT"])


# ==================================
# PART 3: DATA CLEANING
# ==================================

print("\n========== DATA CLEANING ==========")

print("Missing salaries:", employees["salary"].isnull().sum())
print("Duplicate rows:", employees.duplicated().sum())

# Convert salary to numeric
employees["salary"] = pd.to_numeric(
    employees["salary"], errors="coerce"
)

# Fill missing salaries with median
median_salary = employees["salary"].median()

employees["salary"] = employees["salary"].fillna(
    median_salary
)

# Remove duplicate rows
employees = employees.drop_duplicates()

# Correct data types
employees["id"] = employees["id"].astype(int)
employees["salary"] = employees["salary"].astype(int)

print("\nCleaned Employees:")
print(employees)

print("\nMissing values after cleaning:")
print(employees.isnull().sum())

# Save cleaned data
employees.to_csv("reports/cleaned_employees.csv", index=False)


# ==================================
# PART 4: GROUPBY AND MERGE
# ==================================

print("\n========== DEPARTMENT ANALYSIS ==========")

department_summary = employees.groupby("department").agg(
    headcount=("id", "count"),
    average_salary=("salary", "mean"),
    maximum_salary=("salary", "max")
)

print("\nDepartment Summary:")
print(department_summary)

# Load department details
departments = pd.read_csv("data/departments.csv")

# Inner join
inner_join = pd.merge(
    employees, departments, on="department", how="inner"
)

print("\nInner Join:")
print(inner_join)

# Left join
left_join = pd.merge(
    employees, departments, on="department", how="left"
)

print("\nLeft Join:")
print(left_join)

# Outer join
outer_join = pd.merge(
    employees, departments, on="department", how="outer"
)

print("\nOuter Join:")
print(outer_join)

# Find departments with no employees
empty_departments = departments[
    ~departments["department"].isin(employees["department"])
]

print("\nDepartments with no employees:")
print(empty_departments)

# Save analysis results
department_summary.to_csv(
    "reports/department_summary.csv"
)

outer_join.to_csv(
    "reports/outer_join.csv", index=False
)


# ==================================
# PART 5: MATPLOTLIB CHARTS
# ==================================

print("\n========== CREATING CHARTS ==========")

# 1. BAR CHART
plt.figure(figsize=(8, 5))

department_summary["average_salary"].plot(
    kind="bar", label="Average Salary"
)

plt.title("Average Salary by Department")
plt.xlabel("Department")
plt.ylabel("Average Salary")
plt.legend()
plt.tight_layout()
plt.savefig("reports/bar_chart.png")
plt.close()

print("Bar Chart Insight: IT has the highest average salary.")


# 2. HISTOGRAM
plt.figure(figsize=(8, 5))

plt.hist(employees["salary"], bins=5, label="Salary Distribution")

plt.title("Employee Salary Distribution")
plt.xlabel("Salary")
plt.ylabel("Number of Employees")
plt.legend()
plt.tight_layout()
plt.savefig("reports/histogram.png")
plt.close()

print("Histogram Insight: The chart shows the distribution of employee salaries.")


# 3. SCATTER PLOT
plt.figure(figsize=(8, 5))

plt.scatter(
    employees["id"],
    employees["salary"],
    label="Employee Salary"
)

plt.title("Employee ID vs Salary")
plt.xlabel("Employee ID")
plt.ylabel("Salary")
plt.legend()
plt.tight_layout()
plt.savefig("reports/scatter_chart.png")
plt.close()

print("Scatter Insight: The chart compares individual employee salaries.")


# 4. LINE CHART
plt.figure(figsize=(8, 5))

plt.plot(
    employees["id"],
    employees["salary"],
    marker="o",
    label="Salary Trend"
)

plt.title("Employee Salary Trend")
plt.xlabel("Employee ID")
plt.ylabel("Salary")
plt.legend()
plt.tight_layout()
plt.savefig("reports/line_chart.png")
plt.close()

print("Line Chart Insight: The chart shows salary variation across employees.")


print("\n========== TASK 03 COMPLETED ==========")
print("All four charts saved in reports folder.")
print("Cleaned data and department reports saved.")
