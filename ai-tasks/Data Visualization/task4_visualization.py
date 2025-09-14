# Task 4: Titanic Survival Visualization

import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

# -----------------------------
# 1. Load Dataset
# -----------------------------
df = sns.load_dataset("titanic")

# Fill missing values for visualization
df['age'] = df['age'].fillna(df['age'].mean())
df['embark_town'] = df['embark_town'].fillna("Unknown")

# -----------------------------
# 2. Visualization 1: Survival Count
# -----------------------------
plt.figure(figsize=(6,4))
sns.countplot(data=df, x="survived", palette="Set2")
plt.title("Survival Count (0 = Did not survive, 1 = Survived)")
plt.show()

# -----------------------------
# 3. Visualization 2: Survival by Gender
# -----------------------------
plt.figure(figsize=(6,4))
sns.countplot(data=df, x="sex", hue="survived", palette="Set1")
plt.title("Survival by Gender")
plt.show()

# -----------------------------
# 4. Visualization 3: Survival by Passenger Class
# -----------------------------
plt.figure(figsize=(6,4))
sns.countplot(data=df, x="pclass", hue="survived", palette="Set3")
plt.title("Survival by Passenger Class")
plt.show()

# -----------------------------
# 5. Visualization 4: Age Distribution of Survivors vs Non-Survivors
# -----------------------------
plt.figure(figsize=(8,5))
sns.histplot(data=df, x="age", hue="survived", multiple="stack", bins=30, palette="coolwarm")
plt.title("Age Distribution by Survival")
plt.show()
