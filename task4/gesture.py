import numpy as np
from sklearn.ensemble import RandomForestClassifier
X = np.array([
    [1, 0, 0, 0, 0], 
    [0, 1, 1, 0, 0], 
    [1, 1, 1, 1, 1], 
    [0, 0, 0, 0, 0], 
    [1, 0, 0, 0, 0], 
    [0, 1, 1, 0, 0]  
])
y = ['Thumbs Up', 'Peace Sign', 'Open Palm', 'Fist', 'Thumbs Up', 'Peace Sign']
model = RandomForestClassifier(n_estimators=10)
model.fit(X, y)
print("\n--- Gesture Recognition System ---")
print("Enter 1 for Extended, 0 for Folded finger:")
try:
    t = int(input("Thumb: "))
    i = int(input("Index: "))
    m = int(input("Middle: "))
    r = int(input("Ring: "))
    p = int(input("Pinky: "))
    
    user_gesture = np.array([[t, i, m, r, p]])
    res = model.predict(user_gesture)
    print(f"Detected Gesture: {res[0]}")
except ValueError:
    print("Please enter only 0 or 1.")