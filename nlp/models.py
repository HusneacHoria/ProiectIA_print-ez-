"""Parametrizable TF-IDF classification pipelines."""
from __future__ import annotations
import time
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

def classifier_by_name(name:str):
    if name=="Naive Bayes": return MultinomialNB()
    if name=="Linear SVM": return LinearSVC(max_iter=3500)
    if name=="Logistic Regression": return LogisticRegression(max_iter=2000, solver="lbfgs")
    return RandomForestClassifier(n_estimators=120,n_jobs=-1,random_state=42)

def make_pipeline(model_name:str, ngram_max:int=1, max_features:int=5000):
    return Pipeline([("tfidf",TfidfVectorizer(stop_words="english",sublinear_tf=True,ngram_range=(1,ngram_max),max_features=max_features)),("clf",classifier_by_name(model_name))])

def train_evaluate(x_train,x_test,y_train,y_test,model_name,ngram_max,max_features):
    pipe=make_pipeline(model_name,ngram_max,max_features)
    begun=time.perf_counter(); pipe.fit(x_train,y_train); train_time=time.perf_counter()-begun
    pred=pipe.predict(x_test)
    p,r,f,_=precision_recall_fscore_support(y_test,pred,average="weighted",zero_division=0)
    return {"pipeline":pipe,"accuracy":accuracy_score(y_test,pred),"precision":p,"recall":r,"f1":f,"train_time":train_time,"predictions":pred,"confusion":confusion_matrix(y_test,pred)}

def compare_models(x_train,x_test,y_train,y_test,ngram_max,max_features):
    rows=[]; fitted={}
    for name in ["Naive Bayes","Linear SVM","Logistic Regression","Random Forest"]:
        result=train_evaluate(x_train,x_test,y_train,y_test,name,ngram_max,max_features)
        fitted[name]=result
        rows.append({"Model":name,"Accuracy":result["accuracy"],"Precision":result["precision"],"Recall":result["recall"],"F1":result["f1"],"Training time (s)":result["train_time"]})
    return rows,fitted


def compare_dictionary_settings(x_train, x_test, y_train, y_test, model_name: str, max_features: int):
    """Compara dictionare TF-IDF bazate pe 1, 2 si 3 n-grame.

    Este extensia directa a studiilor ngram_range si max_features din laboratorul NLP.
    """
    rows = []
    for ngram_max in (1, 2, 3):
        result = train_evaluate(
            x_train, x_test, y_train, y_test, model_name, ngram_max, max_features
        )
        rows.append({
            "Dictionar TF-IDF": f"1..{ngram_max}-grame",
            "N-gram maxim": ngram_max,
            "Max features": max_features,
            "Accuracy": result["accuracy"],
            "Precision": result["precision"],
            "Recall": result["recall"],
            "F1": result["f1"],
            "Training time (s)": result["train_time"],
        })
    return rows
