# ----------------------------
# Task: Dataset Analysis & Visualization
# ----------------------------

# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ----------------------------
# Task 1: Load and Explore the Dataset
# ----------------------------

# Load Iris dataset
iris = load_iris(as_frame=True)
df = iris.frame

# Show first rows
print("First 5 rows of dataset:")
print(df.head())

# Dataset info
print("\nDataset Info:")
print(df.info())

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Clean missing values (Iris has none, but just in case)
df = df.dropna()

# ----------------------------
# Task 2: Basic Data Analysis
# ----------------------------

print("\nDescriptive statistics:")
print(df.describe())

# Add species column (convert numeric target to names)
df["species"] = df["target"].map(dict(enumerate(iris.target_names)))

# Grouping: Mean petal length per species
grouped = df.groupby("species")["petal length (cm)"].mean()
print("\nAverage petal length per species:")
print(grouped)

# ----------------------------
# Task 3: Data Visualization
# ----------------------------

# 1. Line chart (trend of sepal length across samples)
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length")
plt.plot(df.index, df["petal length (cm)"], label="Petal Length")
plt.title("Trend of Sepal vs Petal Length across samples")
plt.xlabel("Sample Index")
plt.ylabel("Length (cm)")
plt.legend()
plt.show()

# 2. Bar chart (average petal length per species)
plt.figure(figsize=(6,4))
sns.barplot(x="species", y="petal length (cm)", data=df, ci=None)
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3. Histogram (distribution of sepal length)
plt.figure(figsize=(6,4))
plt.hist(df["sepal length (cm)"], bins=15, edgecolor="black")
plt.title("Distribution of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot (sepal length vs petal length)
plt.figure(figsize=(6,4))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df)
plt.title("Sepal Length vs Petal Length by Species")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.show()

# ----------------------------
# Observations
# ----------------------------
print("\nObservations:")
print("- Setosa has much smaller petal length/width compared to the other species.")
print("- Virginica generally has the largest petals and sepals.")
print("- There’s a clear separation between Setosa and the other two species in scatter plots.")
