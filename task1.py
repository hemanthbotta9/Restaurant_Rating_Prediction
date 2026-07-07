import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
data = pd.read_csv("zomato.csv",encoding="latin-1")

data = data.dropna()

print("Dataset Shape:",data.shape)

print(data.head())
# Create a LabelEncoder object
encoder = LabelEncoder()

# Convert all text columns into numbers
for column in data.columns:
    if data[column].dtype == "object":
        data[column] = encoder.fit_transform(data[column].astype(str))

# Display first 5 rows after encoding
print(data.head())
# Features (X) and Target (y)
X = data.drop("Aggregate rating", axis=1)
y = data["Aggregate rating"]

print("X Shape:", X.shape)
print("y Shape:", y.shape)
# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)
# Create the Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

print("Model trained successfully!")
# Make predictions
y_pred = model.predict(X_test)

print("First 10 Predictions:")
print(y_pred[:10])
# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Mean Squared Error:", mse)
print("R2 Score:", r2)


