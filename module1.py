import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


def load_data(path):
    """
    Load the supply chain dataset
    """
    df = pd.read_csv(path, encoding="latin1")
    return df


def preprocess_data(df):
    """
    Clean data and create features for analysis and ML
    """

    # Select only required columns
    columns = [
        "Shipping Mode",
        "Category Name",
        "Customer Country",
        "Days for shipping (real)",
        "Days for shipment (scheduled)",
        "Delivery Status"
    ]

    df = df[columns].dropna()

    # Create delivery delay feature
    df["Delay"] = df["Days for shipping (real)"] - df["Days for shipment (scheduled)"]

    # Create binary delivery risk variable
    df["High_Risk"] = df["Delivery Status"].apply(
        lambda x: 0 if x == "Advance shipping" else 1
    )

    # Encode categorical variables
    categorical_cols = ["Shipping Mode", "Category Name", "Customer Country"]

    for col in categorical_cols:
        encoder = LabelEncoder()
        df[col] = encoder.fit_transform(df[col])

    return df


def train_model(df):
    """
    Train Random Forest model to predict delivery risk
    """

    X = df[
        ["Shipping Mode", "Category Name", "Customer Country", "Delay"]
    ]
    y = df["High_Risk"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    conf_matrix = confusion_matrix(y_test, predictions)

    return accuracy, conf_matrix
