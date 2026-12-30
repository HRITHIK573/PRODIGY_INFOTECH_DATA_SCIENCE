
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ==========================================
# PRODIGY INFOTECH - TASK 02
# DATA CLEANING AND EXPLORATORY DATA ANALYSIS
# ==========================================

# Create folder for graphs
os.makedirs("plots", exist_ok=True)

# ------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------

print("\n========== LOADING DATASET ==========\n")
df = pd.read_csv("train.csv")

print("Dataset loaded successfully!")

print("\nFirst Five Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

# ------------------------------------------
# 2. CHECK MISSING VALUES
# ------------------------------------------

print("\n========== MISSING VALUES ==========\n")

print(df.isnull().sum())

# ------------------------------------------
# 3. CHECK DUPLICATE VALUES
# ------------------------------------------

print("\n========== DUPLICATE RECORDS ==========\n")

print("Duplicate Records:", df.duplicated().sum())

# ------------------------------------------
# 4. DATA CLEANING
# ------------------------------------------

print("\n========== DATA CLEANING ==========\n")

# Remove duplicate records
df = df.drop_duplicates()

# Fill missing Age with median
if "Age" in df.columns:
    df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill missing Fare with median
if "Fare" in df.columns:
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())

# Fill missing Embarked with mode
if "Embarked" in df.columns:
    df["Embarked"] = df["Embarked"].fillna(
        df["Embarked"].mode()[0]
    )

# Create HasCabin feature and remove Cabin
if "Cabin" in df.columns:
    df["HasCabin"] = df["Cabin"].notna().astype(int)
    df = df.drop(columns=["Cabin"])

print("Data cleaning completed!")

# ------------------------------------------
# 5. ENCODE CATEGORICAL VARIABLES
# ------------------------------------------

print("\n========== CATEGORICAL ENCODING ==========\n")

if "Sex" in df.columns:
    df["Sex_encoded"] = df["Sex"].map({
        "male": 0,
        "female": 1
    })

if "Embarked" in df.columns:
    df["Embarked_encoded"] = df["Embarked"].map({
        "S": 0,
        "C": 1,
        "Q": 2
    })

print("Categorical encoding completed!")

# ------------------------------------------
# 6. CHECK CLEANED DATA
# ------------------------------------------

print("\n========== CLEANED DATA ==========\n")

print("Missing Values After Cleaning:")
print(df.isnull().sum())

print("\nCleaned Dataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

# Save cleaned dataset
df.to_csv("titanic_cleaned.csv", index=False)

print("\nCleaned dataset saved successfully!")

# ------------------------------------------
# 7. EXPLORATORY DATA ANALYSIS (EDA)
# ------------------------------------------

print("\n========== EXPLORATORY DATA ANALYSIS ==========\n")

sns.set_theme(style="whitegrid")

# GRAPH 1: SURVIVAL COUNT

plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Survived")

plt.title("Titanic Survival Count")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")

plt.savefig("plots/01_survival_count.png")
plt.show()

# GRAPH 2: SURVIVAL BY GENDER

plt.figure(figsize=(7, 5))

sns.barplot(data=df, x="Sex", y="Survived")

plt.title("Survival Rate by Gender")
plt.xlabel("Gender")
plt.ylabel("Survival Rate")

plt.savefig("plots/02_survival_gender.png")
plt.show()

# GRAPH 3: SURVIVAL BY PASSENGER CLASS

plt.figure(figsize=(7, 5))

sns.barplot(data=df, x="Pclass", y="Survived")

plt.title("Survival Rate by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate")

plt.savefig("plots/03_survival_class.png")
plt.show()

# GRAPH 4: AGE DISTRIBUTION

plt.figure(figsize=(7, 5))

sns.histplot(data=df, x="Age", bins=30, kde=True)

plt.title("Age Distribution of Passengers")
plt.xlabel("Age")
plt.ylabel("Frequency")

plt.savefig("plots/04_age_distribution.png")
plt.show()

# GRAPH 5: FARE DISTRIBUTION

plt.figure(figsize=(7, 5))

sns.boxplot(data=df, x="Pclass", y="Fare")

plt.title("Fare Distribution by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Fare")

plt.savefig("plots/05_fare_distribution.png")
plt.show()

# GRAPH 6: CORRELATION HEATMAP

numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(10, 7))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.savefig("plots/06_correlation_heatmap.png")
plt.show()

# ------------------------------------------
# 8. RELATIONSHIP ANALYSIS
# ------------------------------------------

print("\n========== RELATIONSHIP ANALYSIS ==========\n")

# Survival by Gender
if "Sex" in df.columns:
    print("\nSurvival Rate by Gender:")
    print(df.groupby("Sex")["Survived"].mean() * 100)

# Survival by Passenger Class
if "Pclass" in df.columns:
    print("\nSurvival Rate by Passenger Class:")
    print(df.groupby("Pclass")["Survived"].mean() * 100)

# Survival by Embarked Port
if "Embarked" in df.columns:
    print("\nSurvival Rate by Embarked Port:")
    print(df.groupby("Embarked")["Survived"].mean() * 100)

# ------------------------------------------
# 9. PROJECT CONCLUSION
# ------------------------------------------

print("\n========== PROJECT COMPLETED ==========\n")

print("1. Titanic dataset loaded successfully.")
print("2. Missing values were handled.")
print("3. Duplicate records were removed.")
print("4. Categorical variables were encoded.")
print("5. Statistical analysis was performed.")
print("6. Six EDA graphs were generated.")
print("7. Relationships between variables were analyzed.")

print("\nAll tasks completed successfully!")
