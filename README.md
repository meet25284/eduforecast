# EduForecast: AI-Based Academic Prediction Tool

This is a small ML mini project made with Streamlit. It uses the Students
Performance dataset to predict a student's math score based on their reading
score, writing score, and some background information.

## About the Dataset

The dataset (`StudentsPerformance.csv`) has 1000 rows and 8 columns:

- gender
- race/ethnicity
- parental level of education
- lunch (standard / free-reduced)
- test preparation course (none / completed)
- math score
- reading score
- writing score

There are no missing values in the dataset. The first 5 columns are
categorical and the last 3 are numeric scores.

## Why Math Score as the Target?

The dataset does not have columns like "attendance" or "study hours", so we
used the columns that are actually available. Math score was chosen as the
target because it is a numeric performance measure that can reasonably be
predicted from a student's reading score, writing score, and background
details (gender, parental education, lunch type, test preparation).

## Model Used

Two simple regression models are trained and compared:

- Linear Regression
- Decision Tree Regressor (max depth 4)

The model with the better R2 score on the test data is used for predictions
in the app. Evaluation is done using MAE (Mean Absolute Error) and R2 Score.

## Project Structure

```
EduForecast/
├── app.py                   -> Streamlit app (all the pages)
├── model.py                 -> loads data, prepares it, trains the models
├── StudentsPerformance.csv  -> dataset
├── requirements.txt
└── README.md
```

## How to Run

1. Install the required libraries:
   ```
   pip install -r requirements.txt
   ```

2. Run the Streamlit app:
   ```
   streamlit run app.py
   ```

3. The app will open in your browser. Use the sidebar to move between pages:
   Home, Dataset Overview, Data Visualization, Prediction, Model Performance.
# eduforecast
