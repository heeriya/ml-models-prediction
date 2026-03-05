import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

def predict_salary(age,experience):

    df = pd.read_csv("salary.csv")

    df = df.dropna()

    X = df[['Age','Years of Experience']].astype(float)
    y = df['Salary'].astype(float)

    X_train,X_test,y_train,y_test = train_test_split(
        X,y,test_size=0.2,random_state=42
    )

    model = LinearRegression()
    model.fit(X_train,y_train)

    sample = [[age,experience]]

    prediction = model.predict(sample)

    return round(prediction[0],2)