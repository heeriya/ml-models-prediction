import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

def predict_logistic(age,sex,cp,chol,thalach):

    df = pd.read_csv("heart.csv")

    X = df[['age','sex','cp','chol','thalach']]
    y = df['target']

    X_train,X_test,y_train,y_test = train_test_split(
        X,y,test_size=0.2,random_state=42
    )

    model = LogisticRegression()
    model.fit(X_train,y_train)

    sample = [[age,sex,cp,chol,thalach]]

    prediction = model.predict(sample)

    return prediction[0]