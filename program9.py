# Program 9: Implement a decision tree classifier and visualize its splits.
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

# Load Iris dataset
iris = load_iris()

# Features and target
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create Decision Tree classifier
decision_tree = DecisionTreeClassifier()

# Train classifier
decision_tree.fit(X_train, y_train)

# Visualize Decision Tree
plt.figure(figsize=(12, 8))
plot_tree(
    decision_tree,
    feature_names=iris.feature_names,
    class_names=iris.target_names,
    filled=True
)
plt.title("Decision Tree Classifier - Iris Dataset")
plt.show()
