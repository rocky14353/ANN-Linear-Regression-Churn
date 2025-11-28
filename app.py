import streamlit as st
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
import numpy as np
import pandas as pd
import pickle
import tensorflow as tf

# Load models
with open('scalar.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('one_hot_geo.pkl', 'rb') as f:
    onehotencoder = pickle.load(f)

with open('label_gender.pkl', 'rb') as f:
    labelencoder = pickle.load(f)

model = tf.keras.models.load_model('regression_model.h5')

# Streamlit app
st.title("Customer Salary Prediction")

# User input
geography = st.selectbox('Geography', onehotencoder.categories_[0])
gender = st.selectbox('Gender', labelencoder.classes_)
age = st.slider('Age', 18, 92)
balance = st.number_input('Balance')
credit_score = st.number_input('Credit Score', 300, 850)
tenure = st.slider('Tenure', 0, 10)
num_of_products = st.slider('Number of Products', 1, 4)
has_cr_card = st.selectbox('Has Credit Card', [0, 1])
is_active_member = st.selectbox('Is Active Member', [0, 1])
exited = st.selectbox('Exited', [0, 1])

# Preparing data
input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [labelencoder.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'Exited': [exited]
})

expected_cols = ['CreditScore','Gender','Age','Tenure','Balance',
                 'NumOfProducts','HasCrCard','IsActiveMember','Exited',
                 'Geography_France','Geography_Germany','Geography_Spain']

# One-hot encoding geography
geo_encoded = onehotencoder.transform([[geography]]).toarray()
geo_df = pd.DataFrame(geo_encoded, columns=onehotencoder.get_feature_names_out(['Geography']))

# Combine
final_input = pd.concat([input_data, geo_df], axis=1)[expected_cols]

# Scale
scaled_values = scaler.transform(final_input)

# Predict
if st.button('Predict Salary'):
    prediction = model.predict(scaled_values)
    st.success(f"Predicted Salary: {prediction[0][0]:.2f}")
