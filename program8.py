# Program 8: Implement a linear regression model for regression tasks.
import numpy as np
from sklearn.linear_model import LinearRegression

# Dummy house price data: [house size (sqft), number of bedrooms]
X = np.array([
    [1000, 2],
    [1500, 3],
    [1200, 2],
    [1800, 4],
    [900, 2],
    [2000, 3]
])

# House prices
y = np.array([300000, 400000, 350000, 500000, 280000, 450000])

# Create Linear Regression model
model = LinearRegression()

# Train model
model.fit(X, y)

print("--- Predict House Price ---")
# User input
size = float(input("Enter house size in sqft (e.g. 1300): "))
bedrooms = int(input("Enter number of bedrooms (e.g. 3): "))

# Prepare new data
new_data = np.array([[size, bedrooms]])

# Predict price
predicted_price = model.predict(new_data)

# Display result
print(f"Predicted price for the house: {predicted_price[0]:,.2f}")
