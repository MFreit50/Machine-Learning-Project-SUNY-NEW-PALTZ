import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVR, SVC
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from matplotlib import pyplot as plt
import seaborn as sns

#Read and Load Data
data = pd.read_csv('winequality-red.csv', sep=';')
X = data[['fixed acidity','volatile acidity','citric acid','residual sugar','chlorides','free sulfur dioxide','total sulfur dioxide','density','pH','sulphates','alcohol']]
y = data['quality']

'''
Note:
train test split is done with 80% training and 20% testing data.
random state is set to 42 for reproducibility.
42 is a commonly used arbitrary number in machine learning examples.
'''
#Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Model 1: Linear Regression
def linear_regression(X_train, y_train, X_test):
    linear_regression = LinearRegression()
    linear_regression.fit(X_train, y_train)
    y_pred = linear_regression.predict(X_test)
    return y_pred

#Model 2: Support Vector Regression
def support_vector_regression(X_train, y_train, X_test):
    svr = SVR(kernel='rbf', C=3, gamma=1.14, epsilon=0.1) #C and gamma chosen from research paper
    svr.fit(X_train, y_train)
    y_pred = svr.predict(X_test)
    return y_pred

#Model 3: Decision Tree Regression
def decision_tree_regression(X_train, y_train, X_test):
    decision_tree = DecisionTreeRegressor(random_state=42)
    decision_tree.fit(X_train, y_train)
    y_pred = decision_tree.predict(X_test)
    return y_pred

#Model 4: Random Forest Regression
def random_forest_regression(X_train, y_train, X_test):
    random_forest = RandomForestRegressor(n_estimators=100, random_state=42)
    random_forest.fit(X_train, y_train)
    y_pred = random_forest.predict(X_test)
    return y_pred

#Bonus Models
def logistic_regression(X_train, y_train, X_test):
    logistic_reg = LogisticRegression()
    logistic_reg.fit(X_train, y_train)
    y_pred = logistic_reg.predict(X_test)
    return y_pred

def support_vector_classifier(X_train, y_train, X_test):
    svc = SVC(kernel='rbf', C=1, gamma='scale')
    svc.fit(X_train, y_train)
    y_pred = svc.predict(X_test)
    return y_pred

def decision_tree_classifier(X_train, y_train, X_test):
    decision_tree_clf = DecisionTreeClassifier(random_state=42)
    decision_tree_clf.fit(X_train, y_train)
    y_pred = decision_tree_clf.predict(X_test)
    return y_pred

def random_forest_classifier(X_train, y_train, X_test):
    random_forest_clf = RandomForestClassifier(n_estimators=100, random_state=42)
    random_forest_clf.fit(X_train, y_train)
    y_pred = random_forest_clf.predict(X_test)
    return y_pred

#Evaluation Function
def evaluate_model(y_true, y_pred, model_name):
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"{model_name} Results:")
    print(f"  Mean Squared Error: {mse}")
    print(f"  Mean Absolute Error: {mae}")
    print(f"  R² Score: {r2}")

    np.array(y_true)
    np.array(y_pred)
    #Tolerance level set to 0.25
    within_tolerance = np.abs(y_true - y_pred) <= 0.25
    accuracy = np.mean(within_tolerance) * 100
    print(f"Accuracy within tolerance levels:")
    print(f"  Tolerance 0.25: {accuracy}%")
    
    #Tolerance level set to 0.5
    within_tolerance = np.abs(y_true - y_pred) <= 0.5
    accuracy = np.mean(within_tolerance) * 100
    print(f"  Tolerance 0.5: {accuracy}%")
    
    #Tolerance level set to 1.0
    within_tolerance = np.abs(y_true - y_pred) <= 1.0
    accuracy = np.mean(within_tolerance) * 100
    print(f"  Tolerance 1.0: {accuracy}%\n")
    

#Visualization
def plot_results(y_true, y_pred, model_name):
    '''
    Predicted vs Actual Plot
    Each point represents a test sample.
    x-axis: actual quality score
    y:axis: predicted quality score
    ideally, points should lie on the y=x line (red dashed line).
    '''
    plt.figure(figsize=(6, 6))
    sns.scatterplot(x=y_true, y=y_pred)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')  # y=x line
    plt.xlabel("Actual Quality")
    plt.ylabel("Predicted Quality")
    plt.title(f"{model_name}: Predicted vs Actual")
    plt.show()

    '''
    Residual Plot
    Each point represents a test sample.
    x-axis: actual quality score
    y-axis: residuals (actual - predicted)
    Ideally, residuals should be randomly scattered around zero (horizontal line).
    '''
    residuals = y_true - y_pred
    plt.figure(figsize=(6, 6))
    sns.scatterplot(x=y_true, y=residuals)
    plt.axhline(0, color='red', linestyle='--')
    plt.axhline(0.25, color='blue', linestyle=':')
    plt.axhline(-0.25, color='blue', linestyle=':')
    plt.xlabel("Actual Quality")
    plt.ylabel("Residuals (Actual - Predicted)")
    plt.title(f"{model_name}: Residual Plot")
    plt.show()

    '''
    Plot Distribution
    Compares the distribution of actual vs predicted quality scores.
    x-axis: quality score
    y-axis: density
    Ideally, the two distributions should overlap closely.
    '''
    plt.figure(figsize=(6,6))
    sns.kdeplot(y_true, label="Actual", linewidth=2)
    sns.kdeplot(y_pred, label="Predicted", linewidth=2)
    plt.title(f"{model_name}: Distribution Comparison")
    plt.xlabel("Quality Score")
    plt.legend()
    plt.show()


#Regression Models
y_pred_lin = linear_regression(X_train, y_train, X_test)
y_pred_svr = support_vector_regression(X_train, y_train, X_test)
y_pred_dt = decision_tree_regression(X_train, y_train, X_test)
y_pred_rf = random_forest_regression(X_train, y_train, X_test)

#Evaluate Models
evaluate_model(y_test, y_pred_lin, "Linear Regression")
evaluate_model(y_test, y_pred_svr, "Support Vector Regression")
evaluate_model(y_test, y_pred_dt, "Decision Tree Regression")
evaluate_model(y_test, y_pred_rf, "Random Forest Regression")

# Visualize Models
plot_results(y_test, y_pred_lin, "Linear Regression")
plot_results(y_test, y_pred_svr, "Support Vector Regression")
plot_results(y_test, y_pred_dt, "Decision Tree Regression")
plot_results(y_test, y_pred_rf, "Random Forest Regression")

#Classification Models (Bonus)
y_pred_logistic = logistic_regression(X_train, y_train, X_test)
y_pred_svc = support_vector_classifier(X_train, y_train, X_test)
y_pred_dt_clf = decision_tree_classifier(X_train, y_train, X_test)
y_pred_rf_clf = random_forest_classifier(X_train, y_train, X_test)

#Evaluate Classification Models
evaluate_model(y_test, y_pred_logistic, "Logistic Regression")
evaluate_model(y_test, y_pred_svc, "Support Vector Classifier")
evaluate_model(y_test, y_pred_dt_clf, "Decision Tree Classifier")
evaluate_model(y_test, y_pred_rf_clf, "Random Forest Classifier")

# Visualize Classification Models
plot_results(y_test, y_pred_logistic, "Logistic Regression")
plot_results(y_test, y_pred_svc, "Support Vector Classifier")
plot_results(y_test, y_pred_dt_clf, "Decision Tree Classifier")
plot_results(y_test, y_pred_rf_clf, "Random Forest Classifier")

# Feature Correlation Heatmap
'''
Correlation values range from -1 to 1:
- Positive values indicate that as one feature increases, the other tends to increase.
- Negative values indicate that as one feature increases, the other tends to decrease.
- Values near 0 indicate little or no linear relationship.
'''
'''
plt.figure(figsize=(10,8))
sns.heatmap(data.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Feature Correlation Heatmap (Wine Quality Dataset)")
plt.show()
'''