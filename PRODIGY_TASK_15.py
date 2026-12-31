
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ----------------------------------
# 1. CREATE OUTPUT FOLDER
# ----------------------------------

os.makedirs("output", exist_ok=True)

# ----------------------------------
# 2. LOAD DATASET
# ----------------------------------

file_path = "US_Accidents_March23.csv"

print("Loading accident dataset...")

columns = [
    "ID", "Severity", "Start_Time",
    "Start_Lat", "Start_Lng",
    "State", "City", "Weather_Condition",
    "Temperature(F)", "Visibility(mi)",
    "Junction", "Traffic_Signal",
    "Crossing", "Stop", "Railway"
]

df = pd.read_csv(
    file_path,
    usecols=lambda c: c in columns,
    nrows=200000
)

print("\nDataset loaded successfully!")

print("Dataset shape:", df.shape)

print("\nFirst five records:")
print(df.head())

# ----------------------------------
# 3. DATA CLEANING
# ----------------------------------

print("\nCleaning dataset...")

df.drop_duplicates(subset="ID", inplace=True)

df["Start_Time"] = pd.to_datetime(
    df["Start_Time"], errors="coerce"
)

df.dropna(
    subset=["Start_Time", "Start_Lat",
            "Start_Lng", "Severity"],
    inplace=True
)

df["Hour"] = df["Start_Time"].dt.hour

df["Day"] = df["Start_Time"].dt.day_name()

df["Month"] = df["Start_Time"].dt.month_name()

print("Cleaning completed!")

print("\nMissing values:")
print(df.isnull().sum())

print("\nTotal accidents analyzed:", len(df))

# ----------------------------------
# 4. ACCIDENTS BY HOUR
# ----------------------------------

plt.figure(figsize=(10, 5))

sns.countplot(
    data=df,
    x="Hour",
    color="steelblue"
)

plt.title("Traffic Accidents by Hour")
plt.xlabel("Hour of the Day")
plt.ylabel("Number of Accidents")
plt.tight_layout()

plt.savefig("output/accidents_by_hour.png")
plt.show()

# ----------------------------------
# 5. ACCIDENTS BY DAY
# ----------------------------------

day_order = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday",
    "Sunday"
]

plt.figure(figsize=(10, 5))

sns.countplot(
    data=df,
    x="Day",
    order=day_order,
    color="orange"
)

plt.title("Traffic Accidents by Day")
plt.xlabel("Day of the Week")
plt.ylabel("Number of Accidents")
plt.xticks(rotation=30)

plt.tight_layout()
plt.savefig("output/accidents_by_day.png")
plt.show()

# ----------------------------------
# 6. WEATHER CONDITIONS
# ----------------------------------

weather = df["Weather_Condition"].fillna(
    "Unknown"
).value_counts().head(10)

plt.figure(figsize=(11, 6))

sns.barplot(
    x=weather.values,
    y=weather.index,
    color="skyblue"
)

plt.title("Top 10 Weather Conditions During Accidents")
plt.xlabel("Number of Accidents")
plt.ylabel("Weather Condition")

plt.tight_layout()
plt.savefig("output/weather_conditions.png")
plt.show()

# ----------------------------------
# 7. ROAD CONDITIONS
# ----------------------------------

road_columns = [
    "Junction", "Traffic_Signal",
    "Crossing", "Stop", "Railway"
]

road_data = df[road_columns].fillna(False)

road_counts = road_data.astype(bool).sum()

plt.figure(figsize=(10, 5))

sns.barplot(
    x=road_counts.index,
    y=road_counts.values,
    color="seagreen"
)

plt.title("Accidents Near Road Features")
plt.xlabel("Road Features")
plt.ylabel("Number of Accidents")

plt.xticks(rotation=25)
plt.tight_layout()

plt.savefig("output/road_conditions.png")
plt.show()

# ----------------------------------
# 8. STATE-WISE ACCIDENTS
# ----------------------------------

state_counts = df["State"].value_counts().head(10)

plt.figure(figsize=(10, 6))

sns.barplot(
    x=state_counts.values,
    y=state_counts.index,
    color="coral"
)

plt.title("Top 10 States with Most Accidents")
plt.xlabel("Number of Accidents")
plt.ylabel("State")

plt.tight_layout()
plt.savefig("output/state_accidents.png")
plt.show()

# ----------------------------------
# 9. ACCIDENT HOTSPOT VISUALIZATION
# ----------------------------------

plt.figure(figsize=(10, 7))

plt.scatter(
    df["Start_Lng"],
    df["Start_Lat"],
    alpha=0.25,
    s=2
)

plt.title("Geographical Distribution of Accident Hotspots")
plt.xlabel("Longitude")
plt.ylabel("Latitude")

plt.tight_layout()
plt.savefig("output/accident_hotspots.png")
plt.show()

# ----------------------------------
# 10. SEVERITY ANALYSIS
# ----------------------------------

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Severity",
    color="purple"
)

plt.title("Accident Severity Distribution")
plt.xlabel("Severity Level")
plt.ylabel("Number of Accidents")

plt.tight_layout()
plt.savefig("output/accident_severity.png")
plt.show()

# ----------------------------------
# 11. FINAL RESULTS
# ----------------------------------

print("\n========== FINAL ANALYSIS ==========")

print("Total accidents:", len(df))

print("\nAccidents by severity:")
print(df["Severity"].value_counts().sort_index())

print("\nMost common accident hour:")
print(df["Hour"].value_counts().idxmax())

print("\nMost common accident day:")
print(df["Day"].value_counts().idxmax())

print("\nTop accident states:")
print(state_counts)

print("\nTop weather conditions:")
print(weather)

print("\nAll graphs saved inside output folder!")

print("\nTASK 05 COMPLETED SUCCESSFULLY!")
