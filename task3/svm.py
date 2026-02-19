import numpy as np
from sklearn import svm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
n_samples = 100
n_features = 4096 
X = np.random.rand(n_samples, n_features) 
y = np.random.randint(0, 2, n_samples)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
clf = svm.SVC(kernel='linear')
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
print(f"Model Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
sample_image = np.random.rand(1, n_features)
prediction = clf.predict(sample_image)
label = "Dog" if prediction[0] == 1 else "Cat"
print(f"Prediction for new sample: {label}")