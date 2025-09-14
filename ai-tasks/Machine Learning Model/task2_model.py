# Task 2: Machine Learning Model

import pandas as pd
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# -----------------------------
# 1. Load Dataset
# -----------------------------
df = sns.load_dataset("titanic")

# -----------------------------
# 2. Handle Missing Values
# -----------------------------
df['age'] = df['age'].fillna(df['age'].mean())
df['embark_town'] = df['embark_town'].fillna(df['embark_town'].mode()[0])

# -----------------------------
# 3. Encode Categorical Columns
# -----------------------------
encoder = LabelEncoder()
df['sex'] = encoder.fit_transform(df['sex'])
df['embark_town'] = encoder.fit_transform(df['embark_town'])

# -----------------------------
# 4. Select Useful Features (numeric + encoded only)
# -----------------------------
features = ['pclass', 'sex', 'age', 'fare', 'sibsp', 'parch', 'embark_town']
X = df[features]
y = df['survived']

# -----------------------------
# 5. Scale Numerical Features
# -----------------------------
scaler = StandardScaler()
X[['age', 'fare']] = scaler.fit_transform(X[['age', 'fare']])

# -----------------------------
# 6. Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 7. Train Models
# -----------------------------
# Decision Tree
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
y_pred_dt = dt_model.predict(X_test)

# Logistic Regression
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)
y_pred_lr = lr_model.predict(X_test)

# -----------------------------
# 8. Evaluate Models
# -----------------------------
print("✅ Model Training Completed!\n")

print("Decision Tree Accuracy:", accuracy_score(y_test, y_pred_dt))
print("Logistic Regression Accuracy:", accuracy_score(y_test, y_pred_lr))

print("\nDecision Tree Report:\n", classification_report(y_test, y_pred_dt))
print("\nLogistic Regression Report:\n", classification_report(y_test, y_pred_lr))
