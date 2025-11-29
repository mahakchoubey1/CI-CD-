'''import os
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

    # ---------------------------------------------------------
    # STEP 1: Select Target Column + Move to Last Column
    # ---------------------------------------------------------
    st.subheader("Select Target Column")

    all_cols = df.columns.tolist()
    target_col = st.selectbox("Choose the target column", all_cols)

    if target_col:
        # Move target column to last
        cols = [col for col in all_cols if col != target_col] + [target_col]
        df = df[cols]

        st.success(f"Target column '{target_col}' moved to last position")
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

  # ---------------------------------------------------------
        # STEP 5: Dynamic Prediction UI
        # ---------------------------------------------------------
        st.subheader("Make a Prediction")

        feature_cols = df.columns[:-1]  # all except target
        user_input = {}

        st.write("### Enter feature values")

        for col in feature_cols:
            default_val = float(df[col].median()) if pd.api.types.is_numeric_dtype(df[col]) else 0
            user_value = st.number_input(f"{col}", value=default_val)
            user_input[col] = user_value

        if st.button("Predict"):
            input_array = np.array(list(user_input.values())).reshape(1, -1)
            prediction = model.predict(input_array)[0]

            st.success(f"Prediction: {prediction}")


        '''

import os
import streamlit as st
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from ml_utility import read_data, preprocess_data, train_model, evaluate_model

# ------------------ SESSION STATE ------------------
if "trained_model" not in st.session_state:
    st.session_state.trained_model = None

if "model_trained" not in st.session_state:
    st.session_state.model_trained = False

# ------------------ PATH SETUP ------------------
working_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(working_dir)
dataset_folder = os.path.join(parent_dir, "dataset")
os.makedirs(dataset_folder, exist_ok=True)

dataset_list = [f for f in os.listdir(dataset_folder) if f.endswith(('.csv', '.xlsx'))]

# ------------------ STREAMLIT ------------------
st.set_page_config(page_title='Automate_ML', page_icon='🧠', layout='centered')
st.title('🧠 No-Code ML Model Training')

# ------------------ DATASET SELECTION ------------------
dataset = st.selectbox('Select a dataset', dataset_list, index=None)

if dataset:
    df = read_data(os.path.join(dataset_folder, dataset))

    # ------------------ DROP ID COLUMN EARLY (CRITICAL) ------------------
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    # ------------------ TARGET COLUMN ------------------
    st.subheader("Select Target Column")
    all_cols = df.columns.tolist()
    target_col = st.selectbox("Choose the target column", all_cols)

    if target_col:
        # Move target to last column
        df = df[[c for c in df.columns if c != target_col] + [target_col]]
        st.success(f"Target column '{target_col}' moved to last position")

    # ------------------ MODEL & SCALER CHOICE ------------------
    col1, col2, col3, col4 = st.columns(4)

    scaler_type_list = ['standard', 'minmax']
    model_dictionary = {
        "Logistic Regression": LogisticRegression(),
        "Support Vector Classifier": SVC(),
        "Random Forest Classifier": RandomForestClassifier(),
        "XGBoost Classifier": XGBClassifier()
    }

    with col1:
        selected_target = target_col

    with col2:
        scaler_type = st.selectbox("⚙️ Scaler", scaler_type_list)

    with col3:
        selected_model_name = st.selectbox("🤖 Model", list(model_dictionary.keys()))

    with col4:
        model_name = st.text_input("💾 Model Save Name")

    # ------------------ TRAIN MODEL ------------------
    if st.button("🚀 Train Model"):

        if not model_name.strip():
            st.error("Please enter a valid model name!")
            st.stop()

        X_train, X_test, Y_train, Y_test = preprocess_data(df, selected_target, scaler_type)

        model = model_dictionary[selected_model_name]
        trained = train_model(X_train, Y_train, model, model_name)

        st.session_state.trained_model = trained
        st.session_state.model_trained = True

        accuracy = evaluate_model(trained, X_test, Y_test)
        st.success(f"✅ Test Accuracy: {accuracy}")

    # ------------------ PREDICTION UI ------------------
    st.subheader("Make a Prediction")

    if st.session_state.model_trained:

        feature_cols = list(df.columns[:-1])
        user_input = []

        st.write("### Enter feature values")
        for col in feature_cols:
            default_val = float(df[col].median()) if pd.api.types.is_numeric_dtype(df[col]) else 0
            user_input.append(st.number_input(col, value=default_val))

        if st.button("Predict"):
            arr = np.array(user_input).reshape(1, -1)
            pred = st.session_state.trained_model.predict(arr)[0]
            st.success(f"Prediction: {pred}")

    else:
        st.info("🚀 Train a model first to enable prediction.")



