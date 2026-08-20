# This file has the code for loading the data and training the ML models
# app.py imports these functions and uses them

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# load the dataset from the csv file
def load_data():
    data = pd.read_csv("StudentsPerformance.csv")

    # give the columns shorter names so they are easier to use in code
    data.columns = [
        "gender",
        "race_ethnicity",
        "parental_education",
        "lunch",
        "test_prep",
        "math_score",
        "reading_score",
        "writing_score",
    ]
    return data


# turn the text columns into numbers so the ML model can use them
# we use LabelEncoder for each categorical column
def prepare_data(data):
    encoders = {}
    data_encoded = data.copy()

    categorical_cols = [
        "gender",
        "race_ethnicity",
        "parental_education",
        "lunch",
        "test_prep",
    ]

    for col in categorical_cols:
        le = LabelEncoder()
        data_encoded[col] = le.fit_transform(data_encoded[col])
        encoders[col] = le

    # our target column is math score
    # we predict math score using reading score, writing score and the background info
    feature_cols = [
        "gender",
        "race_ethnicity",
        "parental_education",
        "lunch",
        "test_prep",
        "reading_score",
        "writing_score",
    ]

    X = data_encoded[feature_cols]
    y = data_encoded["math_score"]

    return X, y, encoders, feature_cols


# train two simple regression models and compare them
def train_models(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # model 1 - Linear Regression
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_pred = lr_model.predict(X_test)
    lr_mae = mean_absolute_error(y_test, lr_pred)
    lr_r2 = r2_score(y_test, lr_pred)

    # model 2 - Decision Tree Regressor (kept shallow so it does not overfit)
    dt_model = DecisionTreeRegressor(max_depth=4, random_state=42)
    dt_model.fit(X_train, y_train)
    dt_pred = dt_model.predict(X_test)
    dt_mae = mean_absolute_error(y_test, dt_pred)
    dt_r2 = r2_score(y_test, dt_pred)

    results = {
        "Linear Regression": {"model": lr_model, "mae": lr_mae, "r2": lr_r2},
        "Decision Tree": {"model": dt_model, "mae": dt_mae, "r2": dt_r2},
    }

    return results
