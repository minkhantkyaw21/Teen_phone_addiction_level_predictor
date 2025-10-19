import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression


df = pd.read_csv('teen_phone_addiction_dataset.csv')
df['High_Addiction'] = (df['Addiction_Level'] == 10.0).astype(int)
df = df.drop(columns=['ID', 'Name', 'Location', 'Addiction_Level'])
X = df.drop(columns=['High_Addiction'])
y = df['High_Addiction']

numerical_features = X.select_dtypes(include=['float64', 'int64']).columns
categorical_features = X.select_dtypes(include=['object']).columns

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

preprocessor.fit(X)
X_processed = preprocessor.transform(X)

logistic_model = LogisticRegression(random_state=42)
logistic_model.fit(X_processed, y)

# 2. Streamlit UI Components
st.title('Teen Phone Addiction Level Predictor')
st.markdown('Enter the details below to predict a teen\'s phone addiction level (High or Not High).')

# User input fields
age = st.number_input('Age', min_value=12, max_value=18, value=15)
gender = st.selectbox('Gender', ['Female', 'Male', 'Other'])
school_grade = st.selectbox('School Grade', ['7th', '8th', '9th', '10th', '11th', '12th'])
daily_usage_hours = st.slider('Daily Usage Hours', min_value=0.0, max_value=10.0, value=5.0)
sleep_hours = st.slider('Sleep Hours', min_value=0.0, max_value=12.0, value=7.0)
academic_performance = st.slider('Academic Performance (1-100)', min_value=1, max_value=100, value=75)
social_interactions = st.slider('Social Interactions (1-10)', min_value=1, max_value=10, value=5)
exercise_hours = st.slider('Exercise Hours', min_value=0.0, max_value=5.0, value=1.0)
anxiety_level = st.slider('Anxiety Level (1-10)', min_value=1, max_value=10, value=5)
depression_level = st.slider('Depression Level (1-10)', min_value=1, max_value=10, value=5)
self_esteem = st.slider('Self Esteem (1-10)', min_value=1, max_value=10, value=5)
parental_control = st.radio('Parental Control', (0, 1))
screen_time_before_bed = st.slider('Screen Time Before Bed (Hours)', min_value=0.0, max_value=5.0, value=1.0)
phone_checks_per_day = st.slider('Phone Checks Per Day', min_value=0, max_value=300, value=100)
apps_used_daily = st.slider('Apps Used Daily', min_value=0, max_value=30, value=10)
time_on_social_media = st.slider('Time on Social Media (Hours)', min_value=0.0, max_value=10.0, value=2.0)
time_on_gaming = st.slider('Time on Gaming (Hours)', min_value=0.0, max_value=10.0, value=1.0)
time_on_education = st.slider('Time on Education (Hours)', min_value=0.0, max_value=10.0, value=1.0)
phone_usage_purpose = st.selectbox('Phone Usage Purpose', ['Browsing', 'Other', 'Education', 'Social Media', 'Gaming'])
family_communication = st.slider('Family Communication (1-10)', min_value=1, max_value=10, value=5)
weekend_usage_hours = st.slider('Weekend Usage Hours', min_value=0.0, max_value=15.0, value=8.0)

if st.button('Predict Addiction Level'):
    # Create a DataFrame from user input
    new_data = pd.DataFrame([{
        'Age': age, 'Gender': gender, 'School_Grade': school_grade,
        'Daily_Usage_Hours': daily_usage_hours, 'Sleep_Hours': sleep_hours,
        'Academic_Performance': academic_performance, 'Social_Interactions': social_interactions,
        'Exercise_Hours': exercise_hours, 'Anxiety_Level': anxiety_level,
        'Depression_Level': depression_level, 'Self_Esteem': self_esteem,
        'Parental_Control': parental_control, 'Screen_Time_Before_Bed': screen_time_before_bed,
        'Phone_Checks_Per_Day': phone_checks_per_day, 'Apps_Used_Daily': apps_used_daily,
        'Time_on_Social_Media': time_on_social_media, 'Time_on_Gaming': time_on_gaming,
        'Time_on_Education': time_on_education, 'Phone_Usage_Purpose': phone_usage_purpose,
        'Family_Communication': family_communication, 'Weekend_Usage_Hours': weekend_usage_hours
    }])

    # Preprocess and predict
    preprocessed_data = preprocessor.transform(new_data)
    prediction = logistic_model.predict(preprocessed_data)

    # Display prediction
    if prediction[0] == 1:
        st.error('The predicted addiction level is **High Addiction**.')
    else:
        st.success('The predicted addiction level is **Not High Addiction**.')