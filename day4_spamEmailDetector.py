import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import seaborn as sns
import matplotlib.pyplot as plt

# Load the dataset and split it into training and testing sets

data = pd.read_csv('spambase.csv')
X = data.drop('spam', axis=1) # X is the feature matrix, contains all the columns except the target column spam
y = data['spam'] # This column contains the labels 0 for not spam and 1 for spam

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) # 20% test data, 80% train data, usually train_test_split randomly shuffles the data but if we add a random_state then it makes sure we get the same split everytime

# Train the Logistic Regression model to classify emails as spam or not spam

model = LogisticRegression() # Initializes the Log Reg model
model.fit(X_train, y_train) # Trains the model using the training features (X_train) and the training labels (y_train)
y_pred = model.predict(X_test) # After the model has been trained, this line uses the model to predict the labels spam or not spam. For the test set (X_test) the predicted labels are stored in the variables y_pred

print(X_test) # Optional but can be used to see the test set

# Evaluate the model using accuracy, confusion matrix, precision, recall and f1 score

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"Accuracy: {accuracy}")
print(f"Precision: {precision}")
print(f"Recall: {recall}")
print(f"F1Score: {f1}")

# Visualize the confusion matrix using seaborns heatmap

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.show()