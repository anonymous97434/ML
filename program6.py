# Program 6: Handle missing data, encode categorical variables, and perform feature scaling.
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Create dummy data
data = {
    'Age': [25, 30, None, 28, 35],
    'Gender': ['Female', 'Male', 'Male', 'Female', 'Male'],
    'Income': [50000, 60000, 45000, None, 70000]
}

# Create DataFrame
df = pd.DataFrame(data)

# Handling missing data
imputer = SimpleImputer(strategy='mean')
df[['Age', 'Income']] = imputer.fit_transform(df[['Age', 'Income']])

# Print data after handling missing values
print("Data after handling missing values:")
print(df)

# Encoding categorical variables
encoder = OneHotEncoder()
encoded_data = encoder.fit_transform(df[['Gender']]).toarray()

# Create DataFrame for encoded data
encoded_df = pd.DataFrame(
    encoded_data,
    columns=encoder.get_feature_names_out(['Gender'])
)
# Print encoded data
print("\nData after categorical encoding:")
print(encoded_df)

# Feature scaling
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df[['Age', 'Income']])

# Create DataFrame for scaled data
scaled_df = pd.DataFrame(
    scaled_data,
    columns=['Scaled Age', 'Scaled Income']
)
# Print scaled data
print("\nData after feature scaling:")
print(scaled_df)
