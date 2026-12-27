# Student Performance Prediction

## Project Overview

This project uses Machine Learning to predict students' Performance Index based on different academic and lifestyle factors.

A Linear Regression algorithm is used to train the model and predict student performance.

## Objectives

- Analyse student performance data.
- Identify relationships between different features.
- Build a Machine Learning prediction model.
- Evaluate model performance.
- Predict student Performance Index using new input data.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Machine Learning Algorithm

Linear Regression

## Features Used

- Hours Studied
- Previous Scores
- Sleep Hours
- Sample Question Papers Practiced

## Model Performance

- Mean Absolute Error (MAE): 1.63
- Mean Squared Error (MSE): 4.18
- Root Mean Squared Error (RMSE): 2.03
- R² Score: 0.9887

## Project Files

- `student_performance.py` – Data analysis, model training and evaluation.
- `predict.py` – Predicts student performance using the saved model.
- `student_performance_model.pkl` – Saved trained model.
- `requirements.txt` – Required Python libraries.

## How to Run

1. Install the required libraries:

   `pip install -r requirements.txt`

2. Train and save the model:

   `python student_performance.py`

3. Run the prediction system:

   `python predict.py`

## Conclusion

This project demonstrates how Machine Learning can be used to analyse student data and predict academic performance using Linear Regression.