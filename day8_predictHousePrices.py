# Import necessary libraries
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

# Load the California Housing dataset
housing = fetch_california_housing(as_frame=True)

# Create a dataframe from the dataset
df = housing.frame

print("California Housing data:")
print(df.head()) # Displays the first 5 rows of the dataset

# Features(Independent variables) and target(Dependent variable)
X = df.drop('MedHouseVal', axis=1)
y = df['MedHouseVal']

# Split the dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model using Mean Square Error and R2 score
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error: {mse}")
print(f"R2 Score: {r2}")

print("Model Coefficients:")
print(f"Intercept: {model.intercept_}")
print(f"Coefficients: {model.coef_}")

coeff_df = pd.DataFrame(model.coef_, X.columns, columns=['Coefficient'])

print("Coefficients for each feature:")
print(coeff_df)

# Test the model with new data

new_data = pd.DataFrame({
    'MedInc': [5],  # Median income in block group
    'HouseAge': [30],  # Median house age
    'AveRooms': [6],  # Average rooms per household
    'AveBedrms': [1],  # Average bedrooms per household
    'Population': [500],  # Population in block group
    'AveOccup': [3],  # Average house occupancy
    'Latitude': [34.05],  # Latitude of block group
    'Longitude': [-118.25]  # Longitude of block group
})

predicted_price = model.predict(new_data)
print(f"\n\nPredicted House Price: ${predicted_price[0]:,.2f}")