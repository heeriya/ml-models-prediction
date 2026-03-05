import pandas as pd
from sklearn.linear_model import LinearRegression

def predict_slr(hours):

    df = pd.read_csv("student_performance_mlr_dataset.csv")

    X = df[['StudyHours']]
    y = df['FinalExamScore']

    model = LinearRegression()

    model.fit(X,y)

    sample = [[hours]]

    prediction = model.predict(sample)

    return round(prediction[0],2)