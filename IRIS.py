import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load the data
data = pd.read_csv('Iris.csv')

# Prepare features and target
# Features: SepalLengthCm, SepalWidthCm, PetalLengthCm, PetalWidthCm
X = data[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']]

# Target: Species
y = data['Species']

# Encode the target variable (convert species names to numbers)
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Split data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# Initialize and train the Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Feature importance
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)
print("\nFeature Importance:")
print(feature_importance)

# Example: Make predictions on new data
# You can use the trained model to predict species for new measurements
example_data = pd.DataFrame({
    'SepalLengthCm': [5.1, 6.5],
    'SepalWidthCm': [3.5, 3.0],
    'PetalLengthCm': [1.4, 5.5],
    'PetalWidthCm': [0.2, 1.8]
})
predictions = model.predict(example_data)
predicted_species = label_encoder.inverse_transform(predictions)
print("\nExample Predictions:")
for i, species in enumerate(predicted_species):
    print(f"Sample {i+1}: {species}")