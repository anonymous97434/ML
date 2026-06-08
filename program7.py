# Program 7: Implement a k-Nearest Neighbours (k-NN) classifier on the Iris dataset.
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load Iris dataset
iris = load_iris()

# Features and target
X = iris.data
y = iris.target

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize k-NN classifier
k = 3
knn_classifier = KNeighborsClassifier(n_neighbors=k)

# Train the classifier
knn_classifier.fit(X_train, y_train)

# Predict on testing data
y_pred = knn_classifier.predict(X_test)

# Evaluate accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# Display classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

print("\n--- Predict Custom Flower Class ---")
# Take user input
sepal_length = float(input("Enter Sepal Length (e.g. 5.1): "))
sepal_width = float(input("Enter Sepal Width (e.g. 3.5): "))
petal_length = float(input("Enter Petal Length (e.g. 1.4): "))
petal_width = float(input("Enter Petal Width (e.g. 0.2): "))

# Prepare input for prediction
sample_data = [[sepal_length, sepal_width, petal_length, petal_width]]

# Predict flower type
prediction = knn_classifier.predict(sample_data)

# Display predicted class
print("\nPredicted Flower:", iris.target_names[prediction[0]])
