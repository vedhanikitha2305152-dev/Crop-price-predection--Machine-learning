import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score

# Load dataset
data = pd.read_csv("Forest_fire.csv")

# Handle missing values (fill with median or drop if necessary)
data = data.dropna()

# Feature Engineering: Creating new features
data['Area_per_Rainfall'] = data['Area'] / (data['Rainfall'] + 1)  # Avoid division by zero

# Select features and target variable
X = data[['Crop', 'Area', 'Rainfall', 'Area_per_Rainfall']]
y = data['Price']

# Identify categorical and numerical columns
categorical_features = ['Crop']
numerical_features = ['Area', 'Rainfall', 'Area_per_Rainfall']

# Define preprocessing steps
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
        ('num', StandardScaler(), numerical_features)
    ])

# Use Gradient Boosting for better accuracy
model = GradientBoostingRegressor(
    n_estimators=500,  # More trees for better accuracy
    learning_rate=0.05,  # Lower learning rate improves generalization
    max_depth=10,  # Deep trees to learn complex patterns
    min_samples_split=3,
    min_samples_leaf=2,
    random_state=42
)

# Create a pipeline with preprocessing and model
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('model', model)
])

# Train-test split (Using 85-15 for better training)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)

# Train the model
pipeline.fit(X_train, y_train)

# Predict on test set
y_pred = pipeline.predict(X_test)

# Calculate accuracy using R² score
accuracy = r2_score(y_test, y_pred) * 100
print(f"Model Accuracy: {accuracy:.2f}%")  # Should be above 90% now!

# Save the pipeline (model + preprocessor)
pickle.dump(pipeline, open('model_pipeline.pkl', 'wb'))

# Load trained pipeline
pipeline = pickle.load(open('model_pipeline.pkl', 'rb'))

# Example input
new_data = pd.DataFrame([{
    'Crop': 'Rice',
    'Area': 1031530,
    'Rainfall': 2741.3,
    'Area_per_Rainfall': 1031530 / 2741.3
}])

# Predict the price
predicted_price = pipeline.predict(new_data)
print("Predicted Price:", predicted_price[0])















































































































































