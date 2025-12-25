import streamlit as st
import pandas as pd
import joblib
import os

# Load Model
model_path = 'best_churn_model_14194.pkl'
if os.path.exists(model_path):
    model = joblib.load(model_path)
else:
    st.error("Model file not found. Please run the notebook to generate the model.")
    st.stop()

st.title("Telco Customer Churn Prediction (14194)")

st.sidebar.header("User Input Features")

def user_input_features():
    gender = st.sidebar.selectbox('gender', ('Female', 'Male'))
    SeniorCitizen = st.sidebar.selectbox('SeniorCitizen', (0, 1))
    Partner = st.sidebar.selectbox('Partner', ('Yes', 'No'))
    Dependents = st.sidebar.selectbox('Dependents', ('Yes', 'No'))
    tenure = st.sidebar.slider('tenure', 0, 72, 1)
    PhoneService = st.sidebar.selectbox('PhoneService', ('Yes', 'No'))
    MultipleLines = st.sidebar.selectbox('MultipleLines', ('No phone service', 'No', 'Yes'))
    InternetService = st.sidebar.selectbox('InternetService', ('DSL', 'Fiber optic', 'No'))
    OnlineSecurity = st.sidebar.selectbox('OnlineSecurity', ('No', 'Yes', 'No internet service'))
    OnlineBackup = st.sidebar.selectbox('OnlineBackup', ('Yes', 'No', 'No internet service'))
    DeviceProtection = st.sidebar.selectbox('DeviceProtection', ('No', 'Yes', 'No internet service'))
    TechSupport = st.sidebar.selectbox('TechSupport', ('No', 'Yes', 'No internet service'))
    StreamingTV = st.sidebar.selectbox('StreamingTV', ('No', 'Yes', 'No internet service'))
    StreamingMovies = st.sidebar.selectbox('StreamingMovies', ('No', 'Yes', 'No internet service'))
    Contract = st.sidebar.selectbox('Contract', ('Month-to-month', 'One year', 'Two year'))
    PaperlessBilling = st.sidebar.selectbox('PaperlessBilling', ('Yes', 'No'))
    PaymentMethod = st.sidebar.selectbox('PaymentMethod', ('Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'))
    MonthlyCharges = st.sidebar.number_input('MonthlyCharges', min_value=0.0, value=50.0)
    TotalCharges = st.sidebar.number_input('TotalCharges', min_value=0.0, value=50.0)

    data = {
        'gender': gender,
        'SeniorCitizen': SeniorCitizen,
        'Partner': Partner,
        'Dependents': Dependents,
        'tenure': tenure,
        'PhoneService': PhoneService,
        'MultipleLines': MultipleLines,
        'InternetService': InternetService,
        'OnlineSecurity': OnlineSecurity,
        'OnlineBackup': OnlineBackup,
        'DeviceProtection': DeviceProtection,
        'TechSupport': TechSupport,
        'StreamingTV': StreamingTV,
        'StreamingMovies': StreamingMovies,
        'Contract': Contract,
        'PaperlessBilling': PaperlessBilling,
        'PaymentMethod': PaymentMethod,
        'MonthlyCharges': MonthlyCharges,
        'TotalCharges': TotalCharges
    }
    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input_features()

st.subheader('User Input parameters')
st.write(input_df)

if st.button('Predict'):
    prediction = model.predict(input_df)
    prediction_proba = model.predict_proba(input_df) if hasattr(model, 'predict_proba') else None

    st.subheader('Prediction')
    churn_labels = ['No', 'Yes']
    st.write(churn_labels[prediction[0]])

    if prediction_proba is not None:
        st.subheader('Prediction Probability')
        st.write(pd.DataFrame(prediction_proba, columns=churn_labels))
