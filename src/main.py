'''import pandas as pd
from linear_regression import LinearRegression

data = pd.read_csv('winequality-red.csv', sep=';')
X = data[['fixed acidity','volatile acidity','citric acid','residual sugar','chlorides','free sulfur dioxide','total sulfur dioxide','density','pH','sulphates','alcohol']]
y = data['quality']

model = LinearRegression()
model.fit(X.values, y.values)
predictions = model.predict(X.values)
print(predictions)
print("Loss:", model.loss(X.values, y.values))
'''

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from matplotlib import pyplot as plt
import seaborn as sns

#Read and Load Data
data = pd.read_csv('winequality-red.csv', sep=';')
X = data[['fixed acidity','volatile acidity','citric acid','residual sugar','chlorides','free sulfur dioxide','total sulfur dioxide','density','pH','sulphates','alcohol']]
y = data['quality']

#Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Model 1: Linear Regression
def linear_regression(X_train, y_train, X_test):
    lin_model = LinearRegression()
    lin_model.fit(X_train, y_train)
    y_pred = lin_model.predict(X_test)
    return y_pred

#Model 2: Support Vector Machine
def support_vector_regression(X_train, y_train, X_test):
    svr_model = SVR(kernel='rbf', C=100, gamma=0.1, epsilon=0.1)
    svr_model.fit(X_train, y_train)
    y_pred = svr_model.predict(X_test)
    return y_pred


#Evaluation Function
def evaluate_model(model_name, y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"{model_name} Results:")
    print(f"  Mean Squared Error: {mse}")
    print(f"  Mean Absolute Error: {mae}")
    print(f"  R² Score: {r2}\n")

y_pred_lin = linear_regression(X_train, y_train, X_test)
y_pred_svr = support_vector_regression(X_train, y_train, X_test)

#Evaluate both models
evaluate_model("Linear Regression", y_test, y_pred_lin)
evaluate_model("Support Vector Regression", y_test, y_pred_svr)

# --- Visualization 1: Actual vs Predicted Scatter ---
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred_lin, color='blue', alpha=0.6, label='Linear Regression')
plt.scatter(y_test, y_pred_svr, color='red', alpha=0.6, label='SVR')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2)
plt.xlabel("Actual Wine Quality")
plt.ylabel("Predicted Wine Quality")
plt.title("Actual vs Predicted Wine Quality")
plt.legend()
plt.grid(True)
plt.show()

# --- Visualization 2: Feature Correlation Heatmap ---
plt.figure(figsize=(10,8))
sns.heatmap(data.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Feature Correlation Heatmap (Wine Quality Dataset)")
plt.show()