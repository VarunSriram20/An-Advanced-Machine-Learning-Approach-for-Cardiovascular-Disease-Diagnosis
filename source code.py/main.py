import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, roc_auc_score, roc_curve
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings('ignore')

# Load the dataset
dataset = pd.read_csv('Cardiovascular_dataset.csv')

# Display basic information about the dataset
print('--------------------------')
print('      Input Data       ')
print('--------------------------')
print(dataset.info())
print('---------------------------------------')
print(dataset.describe())
print('---------------------------------------')

# Check for missing values
print("Missing values in the dataset:")
print(dataset.isnull().sum())
print('---------------------------------------')

# Data Visualization
# Correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(dataset.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title("Correlation Heatmap")
plt.show()

# Feature Engineering
# Create a new feature: age group
dataset['age_group'] = pd.cut(dataset['age'], bins=[20, 40, 60, 80], labels=['Young', 'Middle-aged', 'Senior'])

# Convert categorical features to dummy variables
dataset = pd.get_dummies(dataset, columns=['age_group'], drop_first=True)

# Create features and target
X = dataset.drop('target', axis=1)
y = dataset['target']

# Data Scaling (Important for SVM and Gradient Boosting)
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Select top 9 features with highest chi-squared statistics
chi2_features = SelectKBest(chi2, k=9)
X_kbest_features = chi2_features.fit_transform(X_scaled, y)  # Use scaled data for feature selection
print('---------------------------------------')
print('Feature Reduction')
print('---------------------------------------')
print('Original feature number:', X.shape[1])
print('Reduced feature number:', X_kbest_features.shape[1])
print('---------------------------------------')

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_kbest_features, y, test_size=0.2, random_state=1)

# Hyperparameter Tuning for SVM using GridSearchCV
param_grid = {'C': [0.1, 1, 10, 100], 'gamma': [1, 0.1, 0.01, 0.001], 'kernel': ['rbf']}
grid_search = GridSearchCV(SVC(), param_grid, refit=True, verbose=2, cv=5)
grid_search.fit(X_train, y_train)

print("Best parameters for SVM:", grid_search.best_params_)
best_svm = grid_search.best_estimator_

# Evaluate SVM with best parameters
y_pred = best_svm.predict(X_test)

print('---------------------------------------')
print("TESTING ACCURACY OF SVM:")
print(accuracy_score(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("Classification Report:")
print(classification_report(y_test, y_pred))

# ROC Curve for SVM
fpr, tpr, thresholds = roc_curve(y_test, best_svm.decision_function(X_test))
plt.figure()
plt.plot(fpr, tpr, label='ROC Curve (AUC = %0.2f)' % roc_auc_score(y_test, y_pred))
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve for SVM')
plt.legend(loc="lower right")
plt.show()

# Random Forest Classifier
rf = RandomForestClassifier(n_estimators=100, random_state=1)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

# Evaluate Random Forest
print('---------------------------------------')
print("TESTING ACCURACY OF RANDOM FOREST:")
print(accuracy_score(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Feature Importance for Random Forest
importances = rf.feature_importances_
feature_names = X.columns[chi2_features.get_support()]
plt.figure(figsize=(10, 6))
sns.barplot(x=importances, y=feature_names)
plt.title("Feature Importance for Random Forest")
plt.show()

# Gradient Boosting Classifier
gb = GradientBoostingClassifier(n_estimators=100, random_state=1)
gb.fit(X_train, y_train)
y_pred = gb.predict(X_test)

# Evaluate Gradient Boosting
print('---------------------------------------')
print("TESTING ACCURACY OF GRADIENT BOOSTING:")
print(accuracy_score(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Cross-Validation for Gradient Boosting
cv_scores = cross_val_score(gb, X_kbest_features, y, cv=5, scoring='accuracy')
print('---------------------------------------')
print("Cross-Validation Scores for Gradient Boosting:")
print(cv_scores)
print("Mean CV Accuracy:", np.mean(cv_scores))

# Ensemble Voting Classifier
ensemble_voting = VotingClassifier(
    estimators=[('svm', best_svm), ('rf', rf), ('gb', gb)],
    voting='hard')
ensemble_voting.fit(X_train, y_train)
y_pred = ensemble_voting.predict(X_test)

# Evaluate Ensemble Voting Classifier
print('---------------------------------------')
print("TESTING ACCURACY OF ENSEMBLE VOTING CLASSIFIER:")
print(accuracy_score(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Validation of Ensemble Voting Classifier
X_train_v, X_test_v, y_train_v, y_test_v = train_test_split(X_test, y_test, test_size=0.4, random_state=1)
ensemble_voting.fit(X_train_v, y_train_v)
y_pred_validation = ensemble_voting.predict(X_test_v)

print('--------------------------')
print('   Ensemble Validation   ')
print('--------------------------')
print("Validation ACCURACY:")
V_ACC = accuracy_score(y_test_v, y_pred_validation)
print("Validation Accuracy = ", str(V_ACC * 100), ' %')

# Function to get user input for heartbeat and ECG values
def get_user_input():
    print("Please enter the following details:")
    age = float(input("Age: "))
    sex = float(input("Sex (1 = male; 0 = female): "))
    chest_pain_type = float(input("Chest Pain Type (0-3): "))
    resting_bp = float(input("Resting Blood Pressure (in mm Hg): "))
    cholesterol = float(input("Cholesterol (in mg/dl): "))
    fasting_blood_sugar = float(input("Fasting Blood Sugar > 120 mg/dl (1 = true; 0 = false): "))
    resting_ecg = float(input("Resting ECG Results (0-2): "))
    max_heart_rate = float(input("Maximum Heart Rate Achieved: "))
    exercise_angina = float(input("Exercise Induced Angina (1 = yes; 0 = no): "))
    oldpeak = float(input("Oldpeak (ST depression induced by exercise relative to rest): "))
    slope = float(input("Slope of the peak exercise ST segment (0-2): "))
    num_major_vessels = float(input("Number of Major Vessels (0-3): "))
    thalassemia = float(input("Thalassemia (0-3): "))
    
    # Create a dictionary from the input
    user_data = {
        'age': age,
        'sex': sex,
        'chest pain type': chest_pain_type,
        'resting bp s': resting_bp,
        'cholesterol': cholesterol,
        'fasting blood sugar': fasting_blood_sugar,
        'resting ecg': resting_ecg,
        'max heart rate': max_heart_rate,
        'exercise angina': exercise_angina,
        'oldpeak': oldpeak,
        'ST slope': slope,
        'num major vessels': num_major_vessels,
        'thalassemia': thalassemia
    }
    
    # Convert the dictionary to a DataFrame
    user_df = pd.DataFrame([user_data])
    
    return user_df

# Function to process user input and add missing dummy variables
def process_user_input(user_df, scaler, chi2_features, original_columns):
    # Add the missing dummy columns based on the 'age_group' transformation
    user_df['age_group'] = pd.cut(user_df['age'], bins=[20, 40, 60, 80], labels=['Young', 'Middle-aged', 'Senior'])
    user_df = pd.get_dummies(user_df, columns=['age_group'], drop_first=True)
    
    # Ensure all columns from the training data are in the user data (add missing ones with 0)
    for col in original_columns:
        if col not in user_df.columns:
            user_df[col] = 0  # Add missing columns with 0 values
    
    # Reorder the user input columns to match the training data's order
    user_df = user_df[original_columns]
    
    # Scale the user input
    user_scaled = scaler.transform(user_df)
    
    # Apply feature selection (SelectKBest)
    user_kbest = chi2_features.transform(user_scaled)
    
    return user_kbest

# Function to make predictions
def make_prediction(model, user_kbest):
    prediction = model.predict(user_kbest)
    return prediction

# Main function to run the prediction
def run_prediction():
    # Get user input
    user_df = get_user_input()

    # Preprocess the user input (add missing dummies, scale, and apply feature selection)
    user_kbest = process_user_input(user_df, scaler, chi2_features, X.columns)

    # Make predictions using the ensemble voting classifier
    prediction = make_prediction(ensemble_voting, user_kbest)
    
    # Display the result
    if prediction[0] == 0:
        print("The model predicts a LOW risk of heart disease.")
    else:
        print("The model predicts a HIGH risk of heart disease.")

# Run the prediction
run_prediction()
