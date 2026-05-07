# ============================================================
# REGRESSION MODEL USING MACHINE LEARNING
# ============================================================

# -------------------------------
# 1. IMPORT LIBRARIES
# -------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# -------------------------------
# 2. LOAD DATASET
# -------------------------------
# Replace with your dataset path
df = pd.read_csv("dataset.csv")

# Display first 5 rows
print(df.head())

# -------------------------------
# 3. BASIC INFORMATION
# -------------------------------
print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# -------------------------------
# 4. HANDLE MISSING VALUES
# -------------------------------
df = df.dropna()

# -------------------------------
# 5. VISUALIZATIONS
# -------------------------------

# Correlation Heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# Pairplot
sns.pairplot(df)
plt.show()

# Histograms
df.hist(figsize=(12, 10))
plt.suptitle("Feature Distributions")
plt.show()

# -------------------------------
# 6. SELECT FEATURES AND TARGET
# -------------------------------

# Example:
# Last column as target

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# -------------------------------
# 7. TRAIN TEST SPLIT
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# -------------------------------
# 8. CREATE MODEL
# -------------------------------
model = LinearRegression()

# -------------------------------
# 9. TRAIN MODEL
# -------------------------------
model.fit(X_train, y_train)

# -------------------------------
# 10. PREDICTION
# -------------------------------
y_pred = model.predict(X_test)

# -------------------------------
# 11. EVALUATION
# -------------------------------
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print("------------------------")
print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# -------------------------------
# 12. ACTUAL VS PREDICTED
# -------------------------------
results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

print("\nActual vs Predicted")
print(results.head())

# -------------------------------
# 13. VISUALIZATION
# -------------------------------

# Actual vs Predicted Scatter
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Actual vs Predicted")
plt.show()

# Residual Plot
residuals = y_test - y_pred

plt.figure(figsize=(8, 6))
plt.scatter(y_pred, residuals)
plt.axhline(y=0, linestyle='--')
plt.xlabel("Predicted Values")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.show()

# Line Plot
plt.figure(figsize=(10, 6))
plt.plot(range(len(y_test)), y_test.values, label='Actual')
plt.plot(range(len(y_pred)), y_pred, label='Predicted')
plt.legend()
plt.title("Actual vs Predicted Line Plot")
plt.show()

# -------------------------------
# 14. COEFFICIENTS
# -------------------------------
print("\nIntercept:")
print(model.intercept_)

print("\nCoefficients:")
coef_df = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

print(coef_df)

# ============================================================
# END
# ============================================================