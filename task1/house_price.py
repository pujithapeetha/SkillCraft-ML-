import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
data = {
    'SquareFootage': [1500, 2000, 1200, 2500, 1800, 1350, 3000, 2200, 1100, 2800, 1600, 2400],
    'Bedrooms': [3, 4, 2, 4, 3, 3, 5, 3, 2, 4, 3, 4],
    'Bathrooms': [2, 2.5, 1, 3, 2, 1.5, 3.5, 2, 1, 3, 2, 2.5],
    'Price': [300000, 400000, 250000, 500000, 360000, 280000, 600000, 420000, 220000, 550000, 320000, 480000]
}

df = pd.DataFrame(data)
X = df[['SquareFootage', 'Bedrooms', 'Bathrooms']]
y = df['Price']

model = LinearRegression()
model.fit(X, y)

print("--- House Price Predictor is Ready ---")
def get_user_prediction():
    try:
        print("\nEnter the details of the house you want to value:")
        sqft = float(input("Total Square Footage: "))
        beds = float(input("Number of Bedrooms: "))
        baths = float(input("Number of Bathrooms: "))
        user_data = np.array([[sqft, beds, baths]])
        prediction = model.predict(user_data)

        print("-" * 30)
        print(f"Estimated Market Value: ${prediction[0]:,.2f}")
        print("-" * 30)
        
    except ValueError:
        print("Invalid input. Please enter numerical values.")
get_user_prediction()