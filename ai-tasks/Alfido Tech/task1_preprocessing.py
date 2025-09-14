# Task 1: Data Preprocessing

# Import libraries
import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split


df = sns.load_dataset("titanic")
print("First 5 rows of dataset:\n", df.head())

# -----------------------------
# 2. Explore Data
# -----------------------------
print("\nDataset Info:")
print(df.info())

print("\nMissing Values per Column:")
print(df.isnull().sum())

# -----------------------------
# 3. Handle Missing Values
# -----------------------------
# Fill missing 'age' with mean
df['age'].fillna(df['age'].mean(), inplace=True)

# Fill missing 'embark_town' with most frequent value
df['embark_town'].fillna(df['embark_town'].mode()[0], inplace=True)

# -----------------------------
# 4. Encode Categorical Variables
# -----------------------------
encoder = LabelEncoder()
df['sex'] = encoder.fit_transform(df['sex'])           # male=1, female=0
df['embark_town'] = encoder.fit_transform(df['embark_town'])

# -----------------------------
# 5. Feature Scaling
# -----------------------------
scaler = StandardScaler()
df[['age', 'fare']] = scaler.fit_transform(df[['age', 'fare']])

# -----------------------------
# 6. Separate Features & Target
# -----------------------------
X = df.drop('survived', axis=1)   # Features
y = df['survived']                # Target

# -----------------------------
# 7. Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n✅ Preprocessing Done!")
print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)
