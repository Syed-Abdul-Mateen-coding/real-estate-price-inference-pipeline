import os
import joblib
import numpy as np
import pandas as pd


from sklearn.model_selection import StratifiedShuffleSplit as sss
from sklearn.impute import SimpleImputer as si
from sklearn.preprocessing import OneHotEncoder as ohe,StandardScaler as ss

from sklearn.pipeline import Pipeline as pl
from sklearn.compose import ColumnTransformer as ct

from sklearn.linear_model import LinearRegression as lr
from sklearn.tree import DecisionTreeRegressor as dtr
from sklearn.ensemble import RandomForestRegressor as rfr
from sklearn.metrics import root_mean_squared_error as rmse
from sklearn.model_selection import cross_val_score as cvs


model_file="model.pkl"
pipeline_file="pipeline.pkl"


def build_pipeline(num_cols,cat_cols):
    num_pl=pl([("impute",si(strategy="median")),
                ("scaler",ss())
               ])
    
    cat_pl=pl([("encoding",ohe())])


    full_pl=ct([("num",num_pl,num_cols),
                ("cat",cat_pl,cat_cols)])
    
    return full_pl

if not os.path.exists("input_data.csv"):
    file="housing.csv"
    data=pd.read_csv(file)
    data["income_cats"]=pd.cut(data["median_income"],bins=[0.0,1.5,3.0,4.5,6.0,np.inf],labels=[1,2,3,4,5])

    split=sss(random_state=42,test_size=0.2,n_splits=1)
    for _,test_ind in split.split(data,data["income_cats"]):
        test_data=data.iloc[test_ind].drop("income_cats",axis=1).reset_index(drop=True)

    test_labels=pd.DataFrame(test_data["median_house_value"],index=test_data.index,columns=["median_house_value"])
    test_data.drop("median_house_value",inplace=True,axis=1)

    test_data.to_csv("input_data.csv")
    test_labels.to_csv("actual.csv")

    print("'input_data.csv' and 'actual.csv' is created, Alhamdulillah!")


if not os.path.exists(model_file):
    #lets train the modle
    file="housing.csv"
    data=pd.read_csv(file)
    data["income_cats"]=pd.cut(data["median_income"],bins=[0.0,1.5,3.0,4.5,6.0,np.inf],labels=[1,2,3,4,5])

    split=sss(random_state=42,test_size=0.2,n_splits=1)
    for train_ind,_ in split.split(data,data["income_cats"]):
        train_data=data.iloc[train_ind].drop("income_cats",axis=1).reset_index(drop=True)

    data.drop("income_cats",inplace=True,axis=1)
    
    train_labels=train_data["median_house_value"]



    train_data.drop("median_house_value",inplace=True,axis=1)


    train_num_data=train_data.iloc[:,:-1]
    train_cat_data=train_data.iloc[:,-1]



    ppl_train=build_pipeline(train_num_data.columns,[train_cat_data.name])

    prepared_train_data=pd.DataFrame(ppl_train.fit_transform(train_data),columns=ppl_train.get_feature_names_out(),index=train_data.index)



    model=rfr(random_state=42)
    trained=model.fit(prepared_train_data,train_labels)


    joblib.dump(model,model_file)
    joblib.dump(ppl_train,pipeline_file)
    
    print("Our model is now Trained, Alhamdulillah!")

else:
    #lets do inference
    model=joblib.load(model_file)
    pipeline=joblib.load(pipeline_file)

    input_data=pd.read_csv("input_data.csv")

    transformed_input=pd.DataFrame(pipeline.transform(input_data),columns=pipeline.get_feature_names_out())

    predictions=model.predict(transformed_input)

    input_data["predictions"]=predictions

    actual=pd.read_csv("actual.csv")
    input_data["actual_values"]=actual["median_house_value"]

    input_data.to_csv("output.csv",index=False)

    print("inference is completed, result saved in 'output.csv',Alhamdulillah!")