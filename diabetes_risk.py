import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

data = pd.read_csv("diabetes_data.csv")

print("The first 5 rows of data:")
print(data.head())
print(f"\nNumber of patients in the data: {len(data)}")

X = data.drop("Outcome", axis=1)
y = data["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nPatients for training: {len(X_train)}")
print(f"Test patients: {len(X_test)}")

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

print("\nThe model has been trained successfully!")

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"\nAccuracy of the model: {accuracy * 100:.1f}%")

cm = confusion_matrix(y_test, predictions)
print("\nMatrix of error:")
print(cm)
print("(row 1: actually without diabetes | row 2: actually with diabetes")
print("(column 1: estimated without diabetes | column 2: estimated with diabetes)")

new_patient = pd.DataFrame([{
    "Pregnancies": 2,
    "Glucose": 130,
    "BloodPressure": 70,
    "SkinThickness": 25,
    "Insulin": 80,
    "BMI": 28.5,
    "DiabetesPedigreeFunction": 0.5,
    "Age": 35
}])

risk_prediction = model.predict(new_patient)[0]
risk_probability = model.predict_proba(new_patient)[0][1]

print("\n--- Estimation for a new patient ---")
if risk_prediction == 1:
    print(f"Result: With Risk of diabetes")
else:
    print(f"Result: Without Risk of diabetes")
print(f"Probability for diabetes: {risk_probability * 100:.1f}%")
