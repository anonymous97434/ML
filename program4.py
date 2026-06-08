# Program 4: Load and explore a dataset using Pandas.
import pandas as pd

def fileRead():
    # Load CSV file into DataFrame
    df = pd.read_csv("sample.csv")
    
    # Display basic information
    print("Data file information:")
    print(df.info())

    # Display first few rows
    print("\nFirst 5 rows:")
    print(df.head())

    # Display summary statistics
    print("\nData file description:")
    print(df.describe())
    
    # Display unique values for categorical columns
    print("\nUnique values for categorical columns:")
    for column in df.select_dtypes(include='object').columns:
        print(f"{column}: {df[column].unique()}")

if __name__ == "__main__":
    fileRead()
