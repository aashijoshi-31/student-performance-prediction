import pandas as pd
import pickle

# Load the saved model

with open("student_performance_model.pkl", "rb") as file:
    model = pickle.load(file)

print("\n===== STUDENT PERFORMANCE PREDICTION =====")

# Take student details

hours = float(input("Enter Hours Studied: "))
previous_score = float(input("Enter Previous Scores: "))
sleep = float(input("Enter Sleep Hours: "))
papers = float(input("Enter Question Papers Practiced: "))

# Create input DataFrame

new_student = pd.DataFrame({
    "Hours Studied": [hours],
    "Previous Scores": [previous_score],
    "Sleep Hours": [sleep],
    "Sample Question Papers Practiced": [papers]
})

# Predict performance

prediction = model.predict(new_student)

print("\nPredicted Performance Index:", round(prediction[0], 2))