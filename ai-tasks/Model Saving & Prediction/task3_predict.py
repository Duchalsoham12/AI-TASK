# Task 3: Save and Use Trained Model for Prediction

import pandas as pd
import seaborn as sns
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# -----------------------------
# 1. Load Titanic Dataset
# -----------------------------
df = sns.load_dataset("titanic")

# Handle missing values
df['age'] = df['age'].fillna(df['age'].mean())
df['embark_town'] = df['embark_town'].fillna(df['embark_town'].mode()[0])

# Encode categorical variables
encoder = LabelEncoder()
df['sex'] = encoder.fit_transform(df['sex'])
df['embark_town'] = encoder.fit_transform(df['embark_town'])

# Select useful features
features = ['pclass', 'sex', 'age', 'fare', 'sibsp', 'parch', 'embark_town']
X = df[features]
y = df['survived']

# Scale numeric features
scaler = StandardScaler()
X[['age', 'fare']] = scaler.fit_transform(X[['age', 'fare']])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 2. Train Logistic Regression Model
# -----------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# -----------------------------
# 3. Save Model & Scaler
# -----------------------------
joblib.dump(model, "titanic_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("✅ Model and Scaler saved successfully!\n")

# -----------------------------
# 4. Load Model & Make Predictions
# -----------------------------
loaded_model = joblib.load("titanic_model.pkl")
loaded_scaler = joblib.load("scaler.pkl")

# Example new passenger data
# Format: [pclass, sex, age, fare, sibsp, parch, embark_town]
new_passenger = pd.DataFrame([{
    "pclass": 3,         # 3rd class
    "sex": 1,            # male (0 = female, 1 = male)
    "age": 22,
    "fare": 7.25,
    "sibsp": 1,
    "parch": 0,
    "embark_town": 2     # encoded value
}])

# Scale numeric features in new data
new_passenger[['age', 'fare']] = loaded_scaler.transform(new_passenger[['age', 'fare']])

# Predict survival
prediction = loaded_model.predict(new_passenger)
print("🧍 New Passenger Survival Prediction:", "Survived ✅" if prediction[0] == 1 else "Did not survive ❌")
