from sklearn.datasets import load_iris
iris = load_iris()
X = iris.data # shape (150, 4)
Y = iris.target # shape (150,)
print(iris.feature_names, iris.target_names)

from sklearn.model_selection import train_test_split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

from sklearn.tree import DecisionTreeClassifier
model = DecisionTreeClassifier(random_state=42)

model.fit(X_train, Y_train)

Y_pred = model.predict(X_test)

print("Predictions:", Y_pred[:5])
print("True labels:", Y_test[:5])

from sklearn.metrics import accuracy_score
accuracy = accuracy_score(Y_test, Y_pred)
print("Accuracy:", accuracy)

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import seaborn as sns
import matplotlib.pyplot as plt

# Compute the confusion matrix
cm = confusion_matrix(Y_test, Y_pred)

# Plot the confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=iris.target_names, yticklabels=iris.target_names)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show()

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot().figure_.savefig('outputs/confusion_matrix.png')

# --- Save the confusion matrix plot ---
import joblib
from sklearn.datasets import make_classification
# --- Save the model ---
# The typical file extension is '.joblib' or '.pkl' or '.gz' if compressed
filename = 'outputs/iris_classifier_model.joblib'
joblib.dump(model, filename)

print(f"Model saved to {filename}")
