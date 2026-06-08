# Program 5: Visualize the dataset using Matplotlib.
import pandas as pd
import matplotlib.pyplot as plt

def visualizeData():
    # Load CSV file
    df = pd.read_csv("sample.csv")
    print("Dataset Information:")
    print(df.head())

    # Scatter Plot
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.scatter(df["EmpCode"], df["Revenue"])
    plt.title("EmpCode vs Revenue")
    plt.xlabel("EmpCode")
    plt.ylabel("Revenue")

    # Bar Chart
    plt.subplot(1, 2, 2)
    sales_count = df["Sales"].value_counts()
    plt.bar(sales_count.index, sales_count.values)
    plt.title("Sales Product Count")
    plt.xlabel("Products")
    plt.ylabel("Count")
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    visualizeData()
