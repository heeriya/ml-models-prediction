from django.shortcuts import render

from .models_ml.knn_model import predict_knn
from .models_ml.logistics_model import predict_logistic
from .models_ml.mlr_model import predict_salary
from .models_ml.polynomial_model import predict_polynomial
from .models_ml.slr_model import predict_slr


def home(request):
    return render(request,'home.html')


def knn(request):

    result = ""

    if request.method == "POST":

        sl = float(request.POST['sepal_length'])
        sw = float(request.POST['sepal_width'])
        pl = float(request.POST['petal_length'])
        pw = float(request.POST['petal_width'])

        result = predict_knn(sl,sw,pl,pw)

    return render(request,'index.html',{'result':result})


def logistic(request):

    result = ""

    if request.method == "POST":

        age = float(request.POST['age'])
        sex = float(request.POST['sex'])
        cp = float(request.POST['cp'])
        chol = float(request.POST['chol'])
        thalach = float(request.POST['thalach'])

        prediction = predict_logistic(age,sex,cp,chol,thalach)

        if prediction == 1:
            result = "Heart Disease Detected"
        else:
            result = "No Heart Disease"

    return render(request,'logistic.html',{'result':result})


def mlr(request):

    result = ""

    if request.method == "POST":

        age = float(request.POST['age'])
        experience = float(request.POST['experience'])

        result = predict_salary(age,experience)

    return render(request,'mlr.html',{'result':result})

def polynomial(request):

    result = ""

    if request.method == "POST":

        level = float(request.POST['level'])

        result = predict_polynomial(level)

    return render(request,'polynomial.html',{'result':result})

def slr(request):

    result = ""

    if request.method == "POST":

        hours = float(request.POST['hours'])

        result = predict_slr(hours)

    return render(request,'slr.html',{'result':result})