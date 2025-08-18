from sklearn.model_selection import GridSearchCV 
from sklearn.datasets import load_breast_cancer 
from sklearn.ensemble import RandomForestClassifier 
from sklearn.model_selection import train_test_split 
from sklearn.metrics import confusion_matrix,accuracy_score,recall_score,precision_score 
import matplotlib.pyplot as plt 
import seaborn as sns 
import pandas as pd
import mlflow

data=load_breast_cancer()
x=pd.DataFrame(data.data,columns=data.feature_names)
y=pd.Series(data.target,name='target')

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

rf=RandomForestClassifier(random_state=42)

param_grid={
    'n_estimators':[10,50,100],
    'max_depth':[None,10,20,30]
}

grid_search=GridSearchCV(estimator=rf,param_grid=param_grid,cv=5,verbose=2)

mlflow.set_experiment("breast-cancer-rf-classification-tuning")

with mlflow.start_run() as parent:
    grid_search.fit(x_train,y_train)

    for i in range(len(grid_search.cv_results_['params'])):
        with mlflow.start_run(nested=True) as child:
            mlflow.log_params(grid_search.cv_results_["params"][i])
            mlflow.log_metric("accuracy", grid_search.cv_results_["mean_test_score"][i])

    best_params=grid_search.best_params_ 
    best_score=grid_search.best_score_ 

    mlflow.log_params(best_params)

    mlflow.log_metric("best_score", best_score)

    train_df=x_train.copy()
    train_df['target']=y_train
    

    test_df=x_test.copy()
    test_df['target']=y_test
    
    train_df.to_csv("train.csv", index=False)
    test_df.to_csv("test.csv", index=False)
    mlflow.log_artifact("train.csv", artifact_path="dataset")
    mlflow.log_artifact("test.csv", artifact_path="dataset")

    mlflow.log_artifact(__file__)

    mlflow.sklearn.log_model(grid_search.best_estimator_, "random_forest")

    mlflow.set_tag("author", "YUGESH")

    print(best_params)
    print(best_score)

    y_pred = grid_search.best_estimator_.predict(x_test)
    mlflow.log_metric("test_accuracy", accuracy_score(y_test, y_pred))
    mlflow.log_metric("test_precision", precision_score(y_test, y_pred))
    mlflow.log_metric("test_recall", recall_score(y_test, y_pred))