import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.datasets import load_diabetes

# ---------------- Page Config ----------------
st.set_page_config(page_title="Decision Tree Regressor", layout="wide")
st.title("🌳 Decision Tree Regressor – Streamlit Frontend")

# ---------------- Sidebar ----------------
st.sidebar.header("Model Parameters")
max_depth = st.sidebar.slider("Max Depth", 1, 20, 5)
min_samples_split = st.sidebar.slider("Min Samples Split", 2, 10, 2)
test_size = st.sidebar.slider("Test Size", 0.1, 0.4, 0.25)

# ---------------- Dataset ----------------
st.header("Step 1: Load Dataset")
option = st.radio("Choose Dataset", ["Diabetes Dataset", "Upload CSV"])

df = None

if option == "Diabetes Dataset":
    data = load_diabetes(as_frame=True)
    df = data.frame
    st.success("Diabetes dataset loaded")

if option == "Upload CSV":
    file = st.file_uploader("Upload CSV", type="csv")
    if file:
        df = pd.read_csv(file)
        st.success("CSV uploaded")

if df is None:
    st.stop()

# ---------------- Overview ----------------
st.header("Step 2: Dataset Overview")
st.dataframe(df.head())
st.write("Shape:", df.shape)

# ---------------- Target ----------------
st.header("Step 3: Select Target Column")
target = st.selectbox("Target Column", df.columns)

y = df[target]
X = df.drop(columns=[target])
X = X.select_dtypes(include=np.number)

# ---------------- Split ----------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=test_size,
    random_state=42
)

# ---------------- Train ----------------
st.header("Step 4: Train Decision Tree Regressor")

model = DecisionTreeRegressor(
    max_depth=max_depth,
    min_samples_split=min_samples_split,
    random_state=42
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ---------------- Metrics ----------------
st.subheader("Model Performance")
st.write("MSE:", mean_squared_error(y_test, y_pred))
st.write("MAE:", mean_absolute_error(y_test, y_pred))
st.write("R² Score:", r2_score(y_test, y_pred))

# ---------------- Plot ----------------
fig, ax = plt.subplots()
ax.scatter(y_test, y_pred)
ax.set_xlabel("Actual")
ax.set_ylabel("Predicted")
ax.set_title("Actual vs Predicted")
st.pyplot(fig)

# ---------------- Prediction ----------------
st.header("Step 5: Predict New Value")

input_data = []
for col in X.columns:
    input_data.append(st.number_input(col, value=0.0))

if st.button("Predict"):
    input_scaled = scaler.transform([input_data])
    result = model.predict(input_scaled)
    st.success(f"Predicted Value: {result[0]:.2f}")