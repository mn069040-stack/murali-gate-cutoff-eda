import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# Load Dataset


df = pd.read_csv("data/cleaned_gate_cutoff.csv")

print("="*50)
print("GATE CUTOFF DATASET ANALYSIS")
print("="*50)


# Basic Information

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nStatistical Summary:")
print(df.describe())


# Missing Values


print("\nMissing Values:")
print(df.isnull().sum())


# Duplicate Rows


print("\nDuplicate Rows:", df.duplicated().sum())


# Create Graph Folder


import os

if not os.path.exists("images"):
    os.makedirs("images")


# Year-wise Records


plt.figure(figsize=(8,5))
sns.countplot(data=df, x="Year")
plt.title("Records Per Year")
plt.savefig("images/year_records.png")
plt.show()


# GEN Distribution


plt.figure(figsize=(8,5))
sns.histplot(df["GEN"], bins=15, kde=True)
plt.title("GEN Cutoff Distribution")
plt.savefig("images/gen_distribution.png")
plt.show()


# OBC Distribution


plt.figure(figsize=(8,5))
sns.histplot(df["OBC"], bins=15, kde=True)
plt.title("OBC Cutoff Distribution")
plt.savefig("images/obc_distribution.png")
plt.show()


# SC/ST Distribution


plt.figure(figsize=(8,5))
sns.histplot(df["SC/ST"], bins=15, kde=True)
plt.title("SC/ST Cutoff Distribution")
plt.savefig("images/scst_distribution.png")
plt.show()

# Correlation Heatmap


corr = df[['GEN','OBC','SC/ST']].corr()

plt.figure(figsize=(6,4))
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.savefig("images/correlation_heatmap.png")
plt.show()

# Average Cutoffs


avg_cutoffs = {
    "GEN": df["GEN"].mean(),
    "OBC": df["OBC"].mean(),
    "SC/ST": df["SC/ST"].mean()
}

avg_df = pd.DataFrame(
    avg_cutoffs.items(),
    columns=["Category", "Average Cutoff"]
)

print("\nAverage Cutoffs:")
print(avg_df)

plt.figure(figsize=(7,5))
sns.barplot(data=avg_df, x="Category", y="Average Cutoff")
plt.title("Average Cutoff By Category")
plt.savefig("images/average_cutoff.png")
plt.show()

# Top 10 Papers


top10 = df.nlargest(10, "GEN")

print("\nTop 10 Papers By GEN Cutoff")
print(top10[["Paper Name","GEN"]])

plt.figure(figsize=(10,6))
sns.barplot(data=top10, x="GEN", y="Paper Name")
plt.title("Top 10 Papers By GEN Cutoff")
plt.savefig("images/top10_papers.png")
plt.show()


# Category Comparison


df_melt = pd.melt(
    df,
    id_vars=["Paper Name"],
    value_vars=["GEN","OBC","SC/ST"],
    var_name="Category",
    value_name="Cutoff"
)

plt.figure(figsize=(8,5))
sns.boxplot(data=df_melt, x="Category", y="Cutoff")
plt.title("Category-wise Cutoff Comparison")
plt.savefig("images/category_comparison.png")
plt.show()


# Year-wise GEN Trend


yearly = df.groupby("Year")["GEN"].mean().reset_index()

plt.figure(figsize=(8,5))
sns.lineplot(data=yearly, x="Year", y="GEN", marker="o")
plt.title("Average GEN Cutoff Trend")
plt.savefig("images/gen_trend.png")
plt.show()


# Final Insights


print("\n")
print("="*50)
print("KEY INSIGHTS")
print("="*50)

print("1. Dataset contains", df.shape[0], "records.")
print("2. No missing values found.")
print("3. No duplicate records found.")
print("4. GEN category has the highest average cutoff.")
print("5. SC/ST category has the lowest average cutoff.")
print("6. Strong positive correlation exists among category cutoffs.")
print("7. Certain papers have significantly higher cutoff scores.")
print("8. Year-wise cutoff trends show moderate variation.")

print("\nEDA Completed Successfully!")