import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics
import os

# Page configuration
st.set_page_config(
    page_title="Medical Insurance Cost Prediction",
    page_icon="🏥",
    layout="wide"
)

# Title
st.title("🏥 Medical Insurance Cost Prediction")
st.markdown("---")

# Load dataset - correct path (same directory as app.py)
DATA_PATH = os.path.join(os.path.dirname(__file__), "insurance.csv")

@st.cache_data
def load_data():
    insurance_dataset = pd.read_csv(DATA_PATH)
    return insurance_dataset

@st.cache_resource
def train_model(insurance_dataset):
    # Make a copy for processing
    df = insurance_dataset.copy()
    
    # Encoding categorical features
    df.replace({'sex': {'male': 0, 'female': 1}}, inplace=True)
    df.replace({'smoker': {'yes': 0, 'no': 1}}, inplace=True)
    df.replace({'region': {'southeast': 0, 'southwest': 1, 'northeast': 2, 'northwest': 3}}, inplace=True)
    
    # Splitting features and target
    X = df.drop(columns='charges', axis=1)
    Y = df['charges']
    
    # Train test split
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=2)
    
    # Training the model
    regressor = LinearRegression()
    regressor.fit(X_train, Y_train)
    
    # R squared values
    training_data_prediction = regressor.predict(X_train)
    r2_train = metrics.r2_score(Y_train, training_data_prediction)
    
    test_data_prediction = regressor.predict(X_test)
    r2_test = metrics.r2_score(Y_test, test_data_prediction)
    
    return regressor, r2_train, r2_test

# Load and train
insurance_dataset = load_data()
regressor, r2_train, r2_test = train_model(insurance_dataset)

# Sidebar - Dataset Overview
st.sidebar.header("📊 Dataset Overview")
st.sidebar.write(f"**Rows:** {insurance_dataset.shape[0]}")
st.sidebar.write(f"**Columns:** {insurance_dataset.shape[1]}")
st.sidebar.markdown("---")
st.sidebar.header("📈 Model Performance")
st.sidebar.write(f"**R² (Training):** {r2_train:.4f}")
st.sidebar.write(f"**R² (Test):** {r2_test:.4f}")

# Main content - Tabs
tab1, tab2, tab3 = st.tabs(["🔮 Predict", "📊 Data Exploration", "📋 Dataset"])

with tab1:
    st.header("Predict Insurance Cost")
    st.markdown("Enter the details below to predict the medical insurance cost.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=31, step=1)
        sex = st.selectbox("Sex", options=["Male", "Female"])
        bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.74, step=0.1)
    
    with col2:
        children = st.number_input("Number of Children", min_value=0, max_value=10, value=0, step=1)
        smoker = st.selectbox("Smoker", options=["Yes", "No"])
        region = st.selectbox("Region", options=["Southeast", "Southwest", "Northeast", "Northwest"])
    
    # Encode inputs
    sex_encoded = 0 if sex == "Male" else 1
    smoker_encoded = 0 if smoker == "Yes" else 1
    region_map = {"Southeast": 0, "Southwest": 1, "Northeast": 2, "Northwest": 3}
    region_encoded = region_map[region]
    
    if st.button("💰 Predict Insurance Cost", type="primary"):
        input_data = (age, sex_encoded, bmi, children, smoker_encoded, region_encoded)
        input_data_as_numpy_array = np.asarray(input_data)
        input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)
        
        prediction = regressor.predict(input_data_reshaped)
        
        st.success(f"### 💵 Predicted Insurance Cost: **${prediction[0]:,.2f}**")

with tab2:
    st.header("Data Exploration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Age Distribution")
        st.bar_chart(insurance_dataset['age'].value_counts().sort_index())
        
        st.subheader("Sex Distribution")
        st.bar_chart(insurance_dataset['sex'].value_counts())
    
    with col2:
        st.subheader("BMI Distribution")
        st.bar_chart(insurance_dataset['bmi'].value_counts().sort_index())
        
        st.subheader("Smoker Distribution")
        st.bar_chart(insurance_dataset['smoker'].value_counts())
    
    st.subheader("Region Distribution")
    st.bar_chart(insurance_dataset['region'].value_counts())
    
    st.subheader("Charges Distribution")
    st.bar_chart(insurance_dataset['charges'].value_counts().sort_index())
    
    st.subheader("Statistical Summary")
    st.dataframe(insurance_dataset.describe())

with tab3:
    st.header("Insurance Dataset")
    st.dataframe(insurance_dataset)
