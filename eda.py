import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("static/plots", exist_ok=True)
df = pd.read_csv("data/diabetes.csv")

# Glucose histogram & boxplot
plt.figure(figsize=(8,5))
sns.histplot(df['Glucose'], kde=True, bins=30, color='skyblue')
plt.title("Glucose Distribution")
plt.xlabel("Glucose Level")
plt.ylabel("Count")
plt.savefig("static/plots/glucose_histogram.png")
plt.close()

plt.figure(figsize=(6,4))
sns.boxplot(y=df['Glucose'], color='lightgreen')
plt.title("Glucose Boxplot")
plt.ylabel("Glucose Level")
plt.savefig("static/plots/glucose_boxplot.png")
plt.close()

# Correlation heatmap
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("static/plots/correlation_heatmap.png")
plt.close()

# Average features by outcome
df_grouped = df.groupby("Outcome").mean()
plt.figure(figsize=(10,6))
df_grouped.T.plot(kind='bar')
plt.title("Average Feature Values: Diabetic vs Non-Diabetic")
plt.ylabel("Average Value")
plt.xlabel("Features")
plt.xticks(rotation=45)
plt.legend(["Non-Diabetic (0)", "Diabetic (1)"])
plt.tight_layout()
plt.savefig("static/plots/avg_features_by_outcome.png")
plt.close()
