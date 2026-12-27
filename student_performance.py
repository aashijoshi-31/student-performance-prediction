import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("Libraries imported sucessfully!!!")


# Load the dataset 
df = pd.read_csv("Student_Performance.csv")

#Display first 5 rows
print(df.head())

#check dataset shape
print("\nDataset shape: ")
print(df.shape)

#check column names 
print("\n Column Names: ")
print(df.columns)

#Check dataset information
print("\nDataset Information: ")
df.info()

#check missing values
print("\nMissing values")
print(df.isnull().sum())

#Check duplicate records
print("\nDuplicate records: ")
print(df.duplicated().sum())

#Statistical summary
print("\nStatistical Summary: ")
print(df.describe())


#Analyse target variable

print("\nStudent Performance Distribution: ")
print(df["Performance Index"].describe())

#Visualize performance distribution
plt.figure(figsize=(8,5))

sns.histplot(df["Performance Index"], bins=20, kde=True)

plt.title("Distribution of Student Performance")
plt.xlabel("Performance Index")
plt.ylabel("Number of Students")

plt.show()

#Correlation analysis

correlation = df.corr(numeric_only=True)

print("\nCorrelation Matrix: ")
print(correlation)

#Visualize correlation using heatmap
plt.figure(figsize=(10,6))

sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")

plt.title("Correlation Between Student Performance Features")

plt.show()

# Separate Features and Target Variable

X = df.select_dtypes(include=np.number).drop(
    columns=["Performance Index"]
)

y = df["Performance Index"]

# Display the features and target

print("\nFeatures (X):")
print(X.head())

print("\nTarget Variable (y):")
print(y.head())

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)


#split the dataset into training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42 
)

#Display the shapes 

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape: ")
print(X_test.shape)

print("\nTraining Target Shape: ")
print(y_train.shape)

print("\nTesting Target Shape: ")
print(y_test.shape)


#create Linear Regression Model

model = LinearRegression()

#Train the model

model.fit(X_train, y_train)
print("\nModel Trained sucessfully!!")

#make predictions using test data

y_pred = model.predict(X_test)

#Display actual and predicted values

print("\nActual Performance Index: ")
print(y_test.head(10).values)

print("\nPredicted Performance Index: ")
print(y_pred[:10])

# Evaluate the model

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

# Display evaluation results

print("\nModel Evaluation Results")

print("Mean Absolute Error:", mae)

print("Mean Squared Error:", mse)

print("Root Mean Squared Error:", rmse)

print("R2 Score:", r2)


# Actual vs Predicted Values

plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred, alpha=0.5)

plt.xlabel("Actual Performance Index")
plt.ylabel("Predicted Performance Index")

plt.title("Actual vs Predicted Student Performance")

plt.show()


# Feature Importance Analysis

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

feature_importance = feature_importance.sort_values(
    by="Coefficient",
    ascending=False
)

print("\nFeature Importance:")
print(feature_importance)

# Visualize feature coefficients

plt.figure(figsize=(8, 5))

sns.barplot(
    data=feature_importance,
    x="Coefficient",
    y="Feature"
)

plt.title("Feature Coefficients in Student Performance Prediction")
plt.xlabel("Coefficient Value")
plt.ylabel("Features")

plt.show()

#Student Performance PRediction System

print("\n  STUDENT PERFORMSNCE SYSTEM  ")

hours = float(input("Enter hours Studied:  "))
previous_score = float(input("Enter previous scores: "))
sleep = float(input("Enter Sleep hours: "))
papers = int(input("Enter Question Paper Practiced: "))

#create input data
new_student = pd.DataFrame({
    "Hours Studied" : [hours],
    "Previous Scores" : [previous_score],
    "Sleep Hours" :[sleep],
    "Sample Question Papers Practiced" : [papers]
})

#Predict performance

prediction = model.predict(new_student)

print("\n Predicted Performance Index: ", round(prediction[0], 2))


import pickle

# save the trained model

with open("student_performance_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\n Model saved successfully!!")
