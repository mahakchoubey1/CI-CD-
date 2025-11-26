import os
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score

# Get working directories
working_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(working_dir)

# Correct dataset folder
dataset_folder = os.path.join(parent_dir, "dataset")


# ---------- Step 1: Read Data ----------
def read_data(file_name):
    file_path = os.path.join(dataset_folder, file_name)

    if file_path.endswith('.csv'):
        return pd.read_csv(file_path)
    elif file_path.endswith('.xlsx') or file_path.endswith('.xls'):
        return pd.read_excel(file_path)
    else:
        raise ValueError("Unsupported file format")


# ---------- Step 2: Preprocess Data ----------
def preprocess_data(df, target_column, scaler_type):
    X = df.drop(columns=[target_column])
    y = df[target_column]

    # Detect column types
    num_cols = X.select_dtypes(include=['number']).columns.tolist()
    cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Reset indices to avoid alignment issues
    X_train = X_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    # Encode target if needed
    if y_train.dtype == 'object' or y_train.dtype.name == 'category':
        label_enc = LabelEncoder()
        y_train = label_enc.fit_transform(y_train)
        y_test = label_enc.transform(y_test)

    # ---------- Numerical Preprocessing ----------
    if num_cols:
        num_imp = SimpleImputer(strategy='mean')
        X_train[num_cols] = num_imp.fit_transform(X_train[num_cols])
        X_test[num_cols] = num_imp.transform(X_test[num_cols])

        scaler = StandardScaler() if scaler_type == 'standard' else MinMaxScaler()
        X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
        X_test[num_cols] = scaler.transform(X_test[num_cols])

    # ---------- Categorical Preprocessing ----------
    if cat_cols:
        cat_imp = SimpleImputer(strategy='most_frequent')
        X_train[cat_cols] = cat_imp.fit_transform(X_train[cat_cols])
        X_test[cat_cols] = cat_imp.transform(X_test[cat_cols])

        encoder = OneHotEncoder(handle_unknown='ignore')
        X_train_cat = encoder.fit_transform(X_train[cat_cols]).toarray()
        X_test_cat = encoder.transform(X_test[cat_cols]).toarray()

        X_train_cat = pd.DataFrame(
            X_train_cat, columns=encoder.get_feature_names_out(cat_cols)
        )
        X_test_cat = pd.DataFrame(
            X_test_cat, columns=encoder.get_feature_names_out(cat_cols)
        )

        # Reset indices again for safety
        X_train_cat = X_train_cat.reset_index(drop=True)
        X_test_cat = X_test_cat.reset_index(drop=True)

        # Drop + concat
        X_train = pd.concat(
            [X_train.drop(columns=cat_cols).reset_index(drop=True), X_train_cat],
            axis=1
        )
        X_test = pd.concat(
            [X_test.drop(columns=cat_cols).reset_index(drop=True), X_test_cat],
            axis=1
        )

    # Final sanity check
    assert X_train.shape[0] == len(y_train), "Training data size mismatch!"
    assert X_test.shape[0] == len(y_test), "Test data size mismatch!"

    # Final NaN cleanup
    X_train = X_train.fillna(0)
    X_test = X_test.fillna(0)

    return X_train, X_test, y_train, y_test


# ---------- Step 3: Train Model ----------
def train_model(X_train, y_train, model, model_name):
    model.fit(X_train, y_train)

    save_dir = os.path.join(parent_dir, "trained_model")
    os.makedirs(save_dir, exist_ok=True)

    with open(f"{save_dir}/{model_name}.pkl", 'wb') as file:
        pickle.dump(model, file)

    return model


# ---------- Step 4: Evaluate ----------
def evaluate_model(model, X_test, y_test):
    preds = model.predict(X_test)
    acc = round(accuracy_score(y_test, preds), 2)
    return acc

