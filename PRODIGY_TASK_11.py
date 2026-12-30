
import pandas as pd
import matplotlib.pyplot as plt

# STEP 1: Load the population dataset
data = pd.read_csv(
    "population.csv/API_SP.POP.TOTL_DS2_en_csv_v2_66.csv",
    skiprows=4
)

print("Dataset Loaded Successfully!")
print(data.head())

# STEP 2: Find available year columns
year_columns = [
    col for col in data.columns
    if str(col).isdigit()
]

# Select the latest year
latest_year = year_columns[-1]

print("\nSelected Year:", latest_year)

# STEP 3: Convert population values into numbers
data[latest_year] = pd.to_numeric(
    data[latest_year], errors="coerce"
)

# Remove empty values
clean_data = data.dropna(subset=[latest_year]).copy()

# Remove regional and income group entries
clean_data = clean_data[
    clean_data["Country Code"].str.len() == 3
]

print("\nTotal Countries:", len(clean_data))

# STEP 4: Create Histogram
plt.figure(figsize=(10, 6))

plt.hist(
    clean_data[latest_year] / 1000000,
    bins=20,
    edgecolor="black"
)

plt.title("Population Distribution by Country")
plt.xlabel("Population (Millions)")
plt.ylabel("Number of Countries")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("population_histogram.png")
plt.show()

# STEP 5: Find Top 10 Countries
top10 = clean_data.nlargest(10, latest_year)

# STEP 6: Create Bar Chart
plt.figure(figsize=(12, 6))

plt.bar(
    top10["Country Name"],
    top10[latest_year] / 1000000,
    edgecolor="black"
)

plt.title("Top 10 Countries by Population")
plt.xlabel("Country")
plt.ylabel("Population (Millions)")
plt.xticks(rotation=45, ha="right")

plt.tight_layout()
plt.savefig("population_bar_chart.png")
plt.show()

# STEP 7: Display final result
print("\nTop 10 Populated Countries:")
print(top10[["Country Name", latest_year]])

print("\nTASK 01 COMPLETED SUCCESSFULLY!")
