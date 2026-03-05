import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

def predict_knn(sl,sw,pl,pw):

    df = pd.read_csv("iris.csv")

    X = df.iloc[:,0:4]
    y = df.iloc[:,4]

    X_train,X_test,y_train,y_test = train_test_split(
        X,y,test_size=0.2,random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)

    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train,y_train)

    sample = scaler.transform([[sl,sw,pl,pw]])

    prediction = model.predict(sample)

    return prediction[0]