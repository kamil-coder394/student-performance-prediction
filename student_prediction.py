
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Step 1: Create dataset
data = {
    "Study_Hours": [1, 2, 3, 4, 5, 6, 7, 8, 2, 4, 6, 7],
    "Marks":      [25, 35, 45, 55, 65, 75, 85, 95, 32, 58, 72, 88]
}

df = pd.DataFrame(data)

print("Student Dataset:")
print(df)

# Step 2: Separate features and target
X = df[["Study_Hours"]]
y = df["Marks"]

# Step 3: Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Create and train model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 5: Predict test data
predictions = model.predict(X_test)

# Step 6: Evaluate model
print("\nActual Marks:", list(y_test))
print("Predicted Marks:", predictions.round(2))

print("Mean Absolute Error:",
      round(mean_absolute_error(y_test, predictions), 2))

print("R2 Score:",
      round(r2_score(y_test, predictions), 2))

# Step 7: Predict marks for a new student
hours = pd.DataFrame({"Study_Hours": [9]})
predicted_marks = model.predict(hours)

print("\nStudy Hours:", 9)
print("Predicted Marks:", round(predicted_marks[0], 2))

# Step 8: Visualize the model
plt.scatter(X, y, label="Actual Data")
plt.plot(X, model.predict(X), label="Regression Line")

plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Student Performance Prediction")
plt.legend()
plt.show()
