import pandas as pd
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

def predict_polynomial(level):

    df = pd.read_csv("Position_Salaries.csv")

    X = df[['Level']]
    y = df['Salary']

    poly = PolynomialFeatures(degree=4)

    X_poly = poly.fit_transform(X)

    model = LinearRegression()

    model.fit(X_poly,y)

    sample = poly.transform([[level]])

    prediction = model.predict(sample)

    return round(prediction[0],2)