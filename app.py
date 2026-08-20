# EduForecast - AI Based Academic Prediction Tool
# This is a simple Streamlit app for my ML mini project

import streamlit as st
import matplotlib.pyplot as plt

from model import load_data, prepare_data, train_models

st.set_page_config(page_title="EduForecast")

# load and prepare the data once, then cache it so the app does not
# redo this work every time something is clicked
@st.cache_data
def get_data():
    data = load_data()
    return data

@st.cache_resource
def get_trained_models(data):
    X, y, encoders, feature_cols = prepare_data(data)
    results = train_models(X, y)
    return results, encoders, feature_cols

data = get_data()
results, encoders, feature_cols = get_trained_models(data)

# pick whichever model has the better r2 score to use for predictions
if results["Linear Regression"]["r2"] >= results["Decision Tree"]["r2"]:
    best_model_name = "Linear Regression"
else:
    best_model_name = "Decision Tree"

best_model = results[best_model_name]["model"]

# sidebar menu to move between pages
page = st.sidebar.radio(
    "Go to",
    ["Home", "Dataset Overview", "Data Visualization", "Prediction", "Model Performance"],
)

# ---------------- HOME PAGE ----------------
if page == "Home":
    st.title("EduForecast")
    st.subheader("AI-Based Academic Prediction Tool")

    st.write(
        "EduForecast uses student academic and learning information to predict "
        "academic performance and help identify students who may need additional support."
    )

    st.write(
        "This project uses the Students Performance dataset. It looks at a student's "
        "reading score, writing score and background information (gender, parental "
        "education, lunch type, test preparation) to predict their math score."
    )

# ---------------- DATASET OVERVIEW PAGE ----------------
elif page == "Dataset Overview":
    st.title("Dataset Overview")

    col1, col2 = st.columns(2)
    col1.metric("Number of Students", data.shape[0])
    col2.metric("Number of Features", data.shape[1])

    st.write("Here are the first few rows of the dataset:")
    st.dataframe(data.head(10))

    st.write("Basic statistics of the numeric columns:")
    st.write(data.describe())

    st.write("Missing values in each column:")
    st.write(data.isnull().sum())

# ---------------- DATA VISUALIZATION PAGE ----------------
elif page == "Data Visualization":
    st.title("Data Visualization")

    st.write("Reading Score vs Math Score")
    fig1, ax1 = plt.subplots()
    ax1.scatter(data["reading_score"], data["math_score"])
    ax1.set_xlabel("Reading Score")
    ax1.set_ylabel("Math Score")
    st.pyplot(fig1)

    st.write("Writing Score vs Math Score")
    fig2, ax2 = plt.subplots()
    ax2.scatter(data["writing_score"], data["math_score"])
    ax2.set_xlabel("Writing Score")
    ax2.set_ylabel("Math Score")
    st.pyplot(fig2)

    st.write("Distribution of Math Scores")
    fig3, ax3 = plt.subplots()
    ax3.hist(data["math_score"], bins=20)
    ax3.set_xlabel("Math Score")
    ax3.set_ylabel("Number of Students")
    st.pyplot(fig3)

    st.write("Average Math Score by Test Preparation Course")
    avg_by_prep = data.groupby("test_prep")["math_score"].mean()
    fig4, ax4 = plt.subplots()
    ax4.bar(avg_by_prep.index, avg_by_prep.values)
    ax4.set_xlabel("Test Preparation Course")
    ax4.set_ylabel("Average Math Score")
    st.pyplot(fig4)

# ---------------- PREDICTION PAGE ----------------
elif page == "Prediction":
    st.title("Predict Math Score")
    st.write("Fill in the student details below and click the button to predict.")

    gender = st.selectbox("Gender", encoders["gender"].classes_)
    race_ethnicity = st.selectbox("Race/Ethnicity", encoders["race_ethnicity"].classes_)
    parental_education = st.selectbox(
        "Parental Level of Education", encoders["parental_education"].classes_
    )
    lunch = st.selectbox("Lunch Type", encoders["lunch"].classes_)
    test_prep = st.selectbox("Test Preparation Course", encoders["test_prep"].classes_)
    reading_score = st.slider("Reading Score", 0, 100, 70)
    writing_score = st.slider("Writing Score", 0, 100, 70)

    if st.button("Predict Performance"):

        # turn the text inputs into numbers using the same encoders used in training
        input_row = [[
            encoders["gender"].transform([gender])[0],
            encoders["race_ethnicity"].transform([race_ethnicity])[0],
            encoders["parental_education"].transform([parental_education])[0],
            encoders["lunch"].transform([lunch])[0],
            encoders["test_prep"].transform([test_prep])[0],
            reading_score,
            writing_score,
        ]]

        prediction = best_model.predict(input_row)[0]

        st.write("### Predicted Score:", round(prediction, 1))

        # give a simple performance category based on the predicted score
        if prediction >= 85:
            level = "Excellent Performance"
            message = "Based on the provided information, the student is expected to perform excellently."
        elif prediction >= 70:
            level = "Good Performance"
            message = "Based on the provided information, the student is expected to perform well."
        elif prediction >= 50:
            level = "Average Performance"
            message = "Based on the provided information, the student is expected to perform around average."
        else:
            level = "Needs Improvement"
            message = "Based on the provided information, the student may need some extra support."

        st.write("### Predicted Result:", level)
        st.write(message)

# ---------------- MODEL PERFORMANCE PAGE ----------------
elif page == "Model Performance":
    st.title("Model Performance")

    st.write("We tried two simple models to predict the math score and compared them:")

    table_data = {
        "Model": list(results.keys()),
        "MAE": [round(results[m]["mae"], 2) for m in results],
        "R2 Score": [round(results[m]["r2"], 2) for m in results],
    }
    st.table(table_data)

    st.write("Model used for prediction:", best_model_name)

    st.write(
        "MAE (Mean Absolute Error) tells us on average how many points our "
        "prediction is off from the real math score. Lower is better."
    )
    st.write(
        "R2 Score tells us how well the model explains the change in math scores "
        "using the other information. It is between 0 and 1, closer to 1 is better."
    )
