
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
 
import pandas as pd
dataset = pd.read_csv('Cardiovascular_dataset.csv')

print('--------------------------')
print('      Input Data       ')
print('--------------------------')
print(dataset)
print('---------------------------------------')
from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import chi2

# Create features and target
X = dataset.iloc[:, 0:11].values
y = dataset.iloc[:, 11].values

# Convert to categorical data by converting data to integers
X = X.astype(int)
X=abs(X)

# Two features with highest chi-squared statistics are selected
chi2_features = SelectKBest(chi2, k = 9)
X_kbest_features = chi2_features.fit_transform(X, y)
print(X_kbest_features)
print('---------------------------------------')
print('Feature Reduction')
print('---------------------------------------')

# Reduced features
print('Original feature number:', X.shape[1])
print('Reduced feature number:', X_kbest_features.shape[1])
print('---------------------------------------')


from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=1)

from sklearn.svm import SVC
classifier = SVC(kernel='rbf', random_state = 1)
classifier.fit(X_train,y_train)
y_pred=classifier.predict(X_test)




from sklearn.metrics import confusion_matrix, accuracy_score
print('---------------------------------------')

cm = confusion_matrix(y_test, y_pred)
print(cm)
print("TESTING ACCURACY OF SVM:")
accuracy_score(y_test,y_pred)

x_pred=classifier.predict(X_train)

from sklearn.metrics import confusion_matrix, accuracy_score
print('---------------------------------------')

print("TRAINING ACCURACY OF SVM:")
cm = confusion_matrix(y_train, x_pred)
print(cm)
accuracy_score(y_train, x_pred)

# import the class
from sklearn.linear_model import LogisticRegression

# instantiate the model (using the default parameters)
logreg = LogisticRegression(random_state=16)

# fit the model with data
logreg.fit(X_train, y_train)

y_pred = logreg.predict(X_test)

from sklearn.metrics import confusion_matrix, accuracy_score
cm = confusion_matrix(y_test, y_pred)
print('---------------------------------------')

print(cm)
print("TESTING ACCURACY OF Logistic Regression:")
accuracy_score(y_test,y_pred)

from sklearn.neighbors import KNeighborsClassifier  
classifier= KNeighborsClassifier(n_neighbors=5, metric='minkowski', p=2 )  
classifier.fit(X_train, y_train)  
y_pred= classifier.predict(X_test)  

from sklearn.metrics import confusion_matrix, accuracy_score
cm = confusion_matrix(y_test, y_pred)
print('---------------------------------------')

print(cm)
print("TESTING ACCURACY OF KNN:")
accuracy_score(y_test,y_pred)

# splitting X and y into training and testing sets
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=1)

# training the model on training set
from sklearn.naive_bayes import GaussianNB
gnb = GaussianNB()
gnb.fit(X_train, y_train)

# making predictions on the testing set
y_pred = gnb.predict(X_test)

# comparing actual response values (y_test) with predicted response values (y_pred)
from sklearn import metrics
print('---------------------------------------')

print("Gaussian Naive Bayes model accuracy(in %):", metrics.accuracy_score(y_test, y_pred)*100)
print("TESTING ACCURACY OF Naive Bayes:")
print(metrics.accuracy_score(y_test, y_pred)*100)


from sklearn.tree import DecisionTreeClassifier
classifier = DecisionTreeClassifier()
classifier = classifier.fit(X_train,y_train)

#prediction
y_pred = classifier.predict(X_test)#Accuracy
from sklearn import metrics
print('---------------------------------------')

print('Accuracy Score of Decision Tree : ',metrics.accuracy_score(y_test,y_pred))

from sklearn.ensemble import VotingClassifier

## Base Models
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB


ensemble_voting = VotingClassifier(
    estimators = [('dtc',DecisionTreeClassifier(random_state=50)),
                  ('lr', LogisticRegression()),
                 ('knn',KNeighborsClassifier())], 
    voting='hard')
ensemble_voting.fit(X_test,y_test)
y_pred=ensemble_voting.predict(X_test)


print('---------------------------------------')

from sklearn.metrics import accuracy_score
print("TESTING ACCURACY:")
T_acc = accuracy_score(y_test,y_pred)
print('--------------------------')
print('   Ensemble Testing   ')
print('--------------------------')
print("Testing ACCURACY:")
print("Testing Accuracy = ",str(T_acc*100),' %')

# --------

#  Validation

X_train_v, X_test_v, y_train_v, y_test_v = train_test_split(X_test, y_test, test_size=0.4, random_state=1)


ensemble_voting = VotingClassifier(
    estimators = [('dtc',DecisionTreeClassifier(random_state=50)),
                  ('lr', LogisticRegression()),
                 ('knn',KNeighborsClassifier())], 
    voting='hard')
ensemble_voting.fit(X_test_v,y_test_v)
y_pred_validation = ensemble_voting.predict(X_test_v)
print('--------------------------')
print('   Ensemble Validation   ')
print('--------------------------')
print("Validation ACCURACY:")
V_ACC = accuracy_score(y_test_v,y_pred_validation)
print("Validation Accuracy = ",str(V_ACC*100),' %')

