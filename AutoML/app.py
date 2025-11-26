import os
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from ml_utility import (read_data, preprocess_data, train_model, evaluate_model)

# ------------------ PATH SETUP ------------------
working_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(working_dir)

# Correct dataset folder
dataset_folder = os.path.join(parent_dir, "dataset")
os.makedirs(dataset_folder, exist_ok=True)

# Find valid datasets ONLY
dataset_list = [
    f for f in os.listdir(dataset_folder)
    if f.endswith(('.csv', '.xlsx'))
]

# ------------------ STREAMLIT CONFIG ------------------
st.set_page_config(page_title='Automate_ML',
                   page_icon='🧠',
                   layout='centered')

st.title('🧠 No-Code ML Model Training')

# ------------------ DATASET SELECTION ------------------
dataset = st.selectbox(
    'Select a dataset from the dropdown',
    dataset_list,
    index=None
)

if dataset:
    full_path = os.path.join(dataset_folder, dataset)
    df = read_data(full_path)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    # ------------------ USER INPUTS ------------------
    col1, col2, col3, col4 = st.columns(4)

    scaler_type_list = ['standard', 'minmax']
    model_dictionary = {
        "Logistic Regression": LogisticRegression(),
        "Support Vector Classifier": SVC(),
        "Random Forest Classifier": RandomForestClassifier(),
        "XGBoost Classifier": XGBClassifier()
    }

    with col1:
        target_column = st.selectbox("🎯 Target Column", list(df.columns))

    with col2:
        scaler_type = st.selectbox("⚙️ Scaler", scaler_type_list)

    with col3:
        selected_model = st.selectbox("🤖 Model", list(model_dictionary.keys()))

    with col4:
        model_name = st.text_input("💾 Model Save Name")

    # ------------------ TRAIN BUTTON ------------------
    if st.button("🚀 Train Model"):

        if not model_name.strip():
            st.error("Please enter a valid model name!")
            st.stop()

        X_train, X_test, Y_train, Y_test = preprocess_data(df, target_column, scaler_type)

        model_to_train = model_dictionary[selected_model]

        trained_model = train_model(X_train, Y_train, model_to_train, model_name)

        accuracy = evaluate_model(trained_model, X_test, Y_test)

        st.success(f"✅ Test Accuracy: {accuracy}")
