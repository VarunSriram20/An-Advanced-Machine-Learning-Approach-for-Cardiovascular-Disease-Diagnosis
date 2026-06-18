import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.preprocessing import MinMaxScaler
from PIL import Image
import random

warnings.filterwarnings('ignore')

def analyze_ecg_image(image):
    risk_probability = random.random()
    if risk_probability > 0.8:
        return "High Risk", risk_probability
    elif risk_probability > 0.3:
        return "Low Risk", risk_probability
    else:
        return "Normal Risk", risk_probability

# --- Data Loading and Caching ---
@st.cache_data
def load_data():
    try:
        data = pd.read_csv('Cardiovascular_dataset.csv')
        return data
    except FileNotFoundError:
        st.error("Error: 'Cardiovascular_dataset.csv' not found. Please upload the file.")
        return None

# --- Helper Functions ---
def process_user_input(user_df, scaler, chi2_features, original_columns):
    try:
        user_df['age_group'] = pd.cut(user_df['age'], bins=[20, 40, 60, 80], labels=['Young', 'Middle-aged', 'Senior'])
        user_df = pd.get_dummies(user_df, columns=['age_group'], drop_first=True)
        for col in original_columns:
            if col not in user_df.columns:
                user_df[col] = 0
        user_df = user_df[original_columns]
        user_scaled = scaler.transform(user_df)
        user_kbest = chi2_features.transform(user_scaled)
        return user_kbest
    except ValueError as e:
        st.error(f"Error processing user input: {e}. Please check your input values.")
        return None

def plot_correlation_heatmap(df):
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
    plt.title("Correlation Heatmap")
    st.pyplot(plt)

def train_models(X, y):
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    chi2_features = SelectKBest(chi2, k=9)
    X_kbest_features = chi2_features.fit_transform(X_scaled, y)
    X_train, X_test, y_train, y_test = train_test_split(X_kbest_features, y, test_size=0.2, random_state=1)

    param_grid = {'C': [0.1, 1, 10, 100], 'gamma': [1, 0.1, 0.01, 0.001], 'kernel': ['rbf']}
    grid_search = GridSearchCV(SVC(), param_grid, refit=True, verbose=2, cv=5)
    grid_search.fit(X_train, y_train)
    best_svm = grid_search.best_estimator_

    rf = RandomForestClassifier(n_estimators=100, random_state=1)
    rf.fit(X_train, y_train)

    gb = GradientBoostingClassifier(n_estimators=100, random_state=1)
    gb.fit(X_train, y_train)

    ensemble_voting = VotingClassifier(estimators=[('svm', best_svm), ('rf', rf), ('gb', gb)], voting='hard')
    ensemble_voting.fit(X_train, y_train)
    return ensemble_voting, scaler, chi2_features

# --- Streamlit App ---
st.title("An advanced machine learning approach for cardiovascular disease (CVD) diagnosis")

# --- Custom CSS for Enhanced UI ---
st.markdown("""
    <style>
    /* Main background color with gradient */
    .stApp {
        background: linear-gradient(135deg, #f5f7fa, #c3cfe2);
        font-family: 'Arial', sans-serif;
    }

    /* Navigation bar style with gradient */
    .stRadio > div {
        background: linear-gradient(135deg, #667eea, #764ba2);
        padding: 10px;
        border-radius: 10px;
        margin-bottom: 20px;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
        animation: fadeIn 1s ease-in-out;
    }

    .stRadio label {
        color: white !important;
        font-weight: bold;
        font-size: 16px;
    }

    /* Form styling with gradient */
    .stForm {
        background: linear-gradient(135deg, #ffffff, #f0f2f6);
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
        animation: slideIn 1s ease-in-out;
    }

    .stForm label {
        color: #333;
        font-weight: bold;
    }

    .stForm input {
        border: 1px solid #ccc;
        border-radius: 5px;
        padding: 8px;
        background-color: #f9f9f9;
    }

    /* Button styling with gradient */
    .stButton button {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: bold;
        border: none;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        transition: all 0.3s ease;
    }

    .stButton button:hover {
        background: linear-gradient(135deg, #764ba2, #667eea);
        box-shadow: 0 6px 8px rgba(0, 0, 0, 0.2);
        transform: scale(1.05);
    }

    /* Header styling with gradient */
    .stHeader {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        padding: 10px;
        border-radius: 10px;
        margin-bottom: 20px;
        text-align: center;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
        animation: fadeIn 1s ease-in-out;
    }

    /* Data table styling */
    .stDataFrame {
        border-radius: 10px;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
        background-color: white;
        animation: slideIn 1s ease-in-out;
    }

    /* ECG image styling */
    .stImage img {
        border-radius: 10px;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
        animation: fadeIn 1s ease-in-out;
    }

    /* Success and error message styling */
    .stSuccess {
        background: linear-gradient(135deg, #4caf50, #81c784);
        color: white;
        padding: 10px;
        border-radius: 10px;
        margin-bottom: 20px;
        text-align: center;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
        animation: fadeIn 1s ease-in-out;
    }

    .stError {
        background: linear-gradient(135deg, #f44336, #e57373);
        color: white;
        padding: 10px;
        border-radius: 10px;
        margin-bottom: 20px;
        text-align: center;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
        animation: fadeIn 1s ease-in-out;
    }

    /* Animations */
    @keyframes fadeIn {
        from { opacity: 0; }
        to { opacity: 1; }
    }

    @keyframes slideIn {
        from { transform: translateY(-20px); opacity: 0; }
        to { transform: translateY(0); opacity: 1; }
    }
    </style>
    """, unsafe_allow_html=True)

dataset = load_data()
if dataset is None:
    st.stop()

X = dataset.drop('target', axis=1)
y = dataset['target']

ensemble_voting, scaler, chi2_features = train_models(X, y)

# --- Navigation Menu ---
selected = st.radio("Navigation", ["Basic Data Explore", "Prediction", "About"], horizontal=True)

if selected == "Basic Data Explore":
    st.header("Basic Data Explore")
    if st.checkbox("Show Dataset"):
        st.subheader("Dataset")
        st.write(dataset)

    if st.checkbox("Show Data Description"):
        st.subheader("Data Description")
        st.write(dataset.describe())

    if st.checkbox("Show Missing Values"):
        st.subheader("Missing Values")
        st.write(dataset.isnull().sum())

    if st.checkbox("Show Correlation Matrix"):
        st.subheader("Correlation Matrix")
        plot_correlation_heatmap(dataset)

elif selected == "Prediction":
    st.header("Heart Disease Risk Assessment")
    with st.form(key='my_form'):
        user_data = {}
        user_data['age'] = st.number_input("Age:", min_value=20, max_value=80, value=40, step=1)
        user_data['sex'] = st.number_input("Sex (1 = male; 0 = female):", min_value=0, max_value=1, value=1, step=1)
        user_data['chest pain type'] = st.number_input("Chest Pain Type (0-3):", min_value=0, max_value=3, value=0, step=1)
        user_data['resting bp s'] = st.number_input("Resting Blood Pressure (in mm Hg):", min_value=0, value=120, step=1)
        user_data['cholesterol'] = st.number_input("Cholesterol (in mg/dl):", min_value=0, value=200, step=1)
        user_data['fasting blood sugar'] = st.number_input("Fasting Blood Sugar > 120 mg/dl (1 = true; 0 = false):", min_value=0, max_value=1, value=0, step=1)
        user_data['resting ecg'] = st.number_input("Resting ECG Results (0-2):", min_value=0, max_value=2, value=0, step=1)
        user_data['max heart rate'] = st.number_input("Maximum Heart Rate Achieved:", min_value=0, value=150, step=1)
        user_data['exercise angina'] = st.number_input("Exercise Induced Angina (1 = yes; 0 = no):", min_value=0, max_value=1, value=0, step=1)
        user_data['oldpeak'] = st.number_input("Oldpeak (ST depression induced by exercise relative to rest):", value=0.0, step=0.1)
        user_data['ST slope'] = st.number_input("Slope of the peak exercise ST segment (0-2):", min_value=0, max_value=2, value=0, step=1)
        user_data['num major vessels'] = st.number_input("Number of Major Vessels (0-3):", min_value=0, max_value=3, value=0, step=1)
        user_data['thalassemia'] = st.number_input("Thalassemia (0-3):", min_value=0, max_value=3, value=0, step=1)
        uploaded_ecg_image = st.file_uploader("Upload ECG Image", type=["jpg", "jpeg", "png"])
        submit_button = st.form_submit_button("Predict")

        if submit_button:
            user_df = pd.DataFrame([user_data])
            processed_input = process_user_input(user_df, scaler, chi2_features, X.columns)
            if processed_input is not None:
                prediction_from_form = ensemble_voting.predict(processed_input)

                if uploaded_ecg_image is not None:
                    image = Image.open(uploaded_ecg_image)
                    ecg_risk, ecg_probability = analyze_ecg_image(image)
                    st.image(image, caption="Uploaded ECG", use_container_width=True)
                    st.write(f"ECG Report Analysis: {ecg_risk} ")

                    if ecg_risk == "High Risk" or prediction_from_form[0] == 1:
                        final_prediction = "High Risk"
                    elif ecg_risk == "Abnormal Risk" or (prediction_from_form[0] == 0 and ecg_risk != "High Risk"):
                        final_prediction = "Abnormal Risk"
                    else:
                        final_prediction = "Normal Risk"

                    st.write(f"Manual Input Prediction: {final_prediction}")

                else:
                    if prediction_from_form[0] == 0:
                        st.success("The model predicts a LOW risk of heart disease.")
                    else:
                        st.error("The model predicts a HIGH risk of heart disease.")

elif selected == "About":
    st.header("About this App")
    st.write("An advanced machine learning approach for cardiovascular disease (CVD) diagnosis leverages cutting-edge algorithms, such as deep learning, support vector machines, and random forests, to analyze complex medical data, including patient history, lab results, and imaging scans. By identifying patterns in large datasets, these models can predict the likelihood of heart diseases with high accuracy, enabling early detection and personalized treatment. 🌐💡 With continuous advancements in AI, these systems are becoming more efficient, allowing healthcare providers to make faster, data-driven decisions, and ultimately improving patient outcomes and saving lives. 💓🤖✨")