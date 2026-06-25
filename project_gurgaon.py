import pandas as pd
import numpy as np

def read_data(file):
    data=pd.read_csv(file)
    return data


data=read_data("housing.csv")
# data.info()
# print()
# print(data.head())



#######-----------------Manual-----------------------------

# # print(data.describe().loc["max","median_income"])
# data["income_cats"]=pd.cut(data["median_income"],bins=[0.0,1.5,3.0,4.5,6.0,np.inf],labels=[1,2,3,4,5])
# # print(data["income_cats"].value_counts())

# import matplotlib.pyplot as plt

# # data["income_cats"].value_counts().sort_index().plot.bar(rot=0,grid=True)
# # plt.title("data_lookup")
# # plt.xlabel("bins")
# # plt.ylabel("income_counts")
# # plt.tight_layout()
# # plt.show()

# from sklearn.model_selection import StratifiedShuffleSplit as sss
# split=sss(n_splits=1,test_size=0.2,random_state=42)


# for train_ind,test_ind in split.split(data,data["income_cats"]):
#     train_data=data.iloc[train_ind].copy()
#     test_data=data.iloc[test_ind].copy()

# train_data=train_data.reset_index(drop=True)
# test_data=test_data.reset_index(drop=True)


# train_data=train_data.drop(labels="income_cats",axis=1)
# train_labels=train_data["median_house_value"]
# train_data=train_data.drop(labels="median_house_value",axis=1)

# test_data=test_data.drop(labels="income_cats",axis=1)
# test_labels=test_data["median_house_value"]
# test_data=test_data.drop(labels="median_house_value",axis=1)



# # data["income_cats"].value_counts().sort_index().plot.bar(rot=0,grid=True)
# # plt.title("train_lookup")
# # plt.xlabel("bins")
# # plt.ylabel("income_counts")
# # plt.tight_layout()
# # plt.show()


# # data["income_cats"].value_counts().sort_index().plot.bar(rot=0,grid=True)
# # plt.title("test_lookup")
# # plt.xlabel("bins")
# # plt.ylabel("income_counts")
# # plt.tight_layout()
# # plt.show()



# # print()
# # print(train_data.info())
# # print(test_data.info())


# num_train_data=train_data.iloc[:,:-1]
# cat_train_data=train_data.iloc[:,-1]


# # print(num_train_data)
# # print(cat_train_data)




# from sklearn.impute import SimpleImputer as si
# imputer=si(strategy="median")
# num_train_data=pd.DataFrame(imputer.fit_transform(num_train_data),index=num_train_data.index,columns=num_train_data.columns)

# # print(num_train_data)


# cat_train_data=pd.DataFrame(cat_train_data,index=num_train_data.index,columns=["ocean_proximity"])
# from sklearn.preprocessing import OneHotEncoder as ohe
# encoder=ohe()
# encoded=(encoder.fit_transform(cat_train_data).toarray())

# # print(encoder.categories_)

# encoded=pd.DataFrame(encoded,columns=encoder.get_feature_names_out(),index=cat_train_data.index)

# num_train_data=pd.concat([num_train_data,encoded],axis=1)

# # print(num_train_data.head())

# from sklearn.preprocessing import StandardScaler as ss
# scaler=ss()
# num_train_data=pd.DataFrame(scaler.fit_transform(num_train_data),index=num_train_data.index,columns=num_train_data.columns)

# train_data=num_train_data

# print(train_data)
# print(train_labels)




























#######-----------------Pipeline-----------------------------

from sklearn.model_selection import StratifiedShuffleSplit as sss
from sklearn.impute import SimpleImputer as si
from sklearn.preprocessing import OneHotEncoder as ohe,StandardScaler as ss

from sklearn.pipeline import Pipeline as pl
from sklearn.compose import ColumnTransformer as ct


data["income_cats"]=pd.cut(data["median_income"],bins=[0.0,1.5,3.0,4.5,6.0,np.inf],labels=[1,2,3,4,5])

split=sss(n_splits=1,test_size=0.2,random_state=42)
for train_ind,test_ind in split.split(data,data["income_cats"]):
    train_data=data.iloc[train_ind].drop(labels="income_cats",axis=1).reset_index(drop=True)
    test_data=data.iloc[test_ind].drop(labels="income_cats",axis=1).reset_index(drop=True)


data.drop("income_cats",inplace=True,axis=1)

train_labels=train_data["median_house_value"]
train_data=train_data.drop(labels="median_house_value",axis=1)

test_labels=test_data["median_house_value"]
test_data=test_data.drop(labels="median_house_value",axis=1)




num_train_data=train_data.iloc[:,:-1]
cat_train_data=train_data.iloc[:,-1]

#pipeline for num_train_data
num_pl=pl([("impute",si(strategy="median")),
      ("scaler",ss())])


#pipeline for cat_train_data
cat_pl=pl([("encoder",ohe(handle_unknown="ignore"))])


#Constructing a full pipeline
num_cols=list(num_train_data.columns)
cat_cols=["ocean_proximity"]

full_pl=ct([
    ("num",num_pl,num_cols),
    ("cat",cat_pl,cat_cols)
])

#Transform the data

prepared_train_data=full_pl.fit_transform(train_data)
prepared_train_data=pd.DataFrame(prepared_train_data,index=train_data.index,columns=full_pl.get_feature_names_out())

prepared_test_data=full_pl.transform(test_data)
prepared_test_data=pd.DataFrame(prepared_test_data,index=test_data.index,columns=full_pl.get_feature_names_out())



# print(prepared_data.head())
# print(prepared_data.info())

#Training ML models

from sklearn.linear_model import LinearRegression as lr
from sklearn.tree import DecisionTreeRegressor as dtr
from sklearn.ensemble import RandomForestRegressor as rfr
from sklearn.metrics import root_mean_squared_error as rmse
from sklearn.model_selection import cross_val_score as cvs

#selecting appropriate ml model

#linear regressor model
model=lr()
# trained=model.fit(prepared_train_data,train_labels)
# predictions=trained.predict(prepared_test_data)
# error=rmse(test_labels,predictions)
#cvs created works on fresh models internally and will not use trained mode at all the one we trained above
# print("lr:",error)
scores = cvs(model,prepared_train_data,train_labels,cv=5,scoring="neg_root_mean_squared_error")
rmse_scores=-scores
print(rmse_scores.mean())


#Decission tree regressor model
model=dtr()
# trained=model.fit(prepared_train_data,train_labels)
# predictions=trained.predict(prepared_test_data)
# error=rmse(test_labels,predictions)
# print("dtr:",error)
scores = cvs(model,prepared_train_data,train_labels,cv=5,scoring="neg_root_mean_squared_error")
rmse_scores=-scores
print(rmse_scores.mean())


#Random forest tree regressor
model=rfr()
# trained=model.fit(prepared_train_data,train_labels)
# predictions=trained.predict(prepared_test_data)
# error=rmse(test_labels,predictions)
# print("rfr:",error)
scores = cvs(model,prepared_train_data,train_labels,cv=5,scoring="neg_root_mean_squared_error")
rmse_scores=-scores
print(rmse_scores.mean())


#random forest tree regressor is the best model as it gives least error


#evaluating the chosen model

curr_model=rfr(random_state=42)
curr_model.fit(prepared_train_data,train_labels)

#evaluating model
predictions=curr_model.predict(prepared_test_data)
final_error=rmse(predictions,test_labels)
print("curr_model test rmse:",final_error)

#rmse and cv error are close so there is no overfitting or data leaks hence model performance is good




#Hyperparameter tuning

from sklearn.model_selection import GridSearchCV as gscv
params = {
    "n_estimators": [50, 100],
    "max_depth": [10, 20, None],
    "min_samples_split": [2, 5],
}
#setting up gscv
model=rfr(random_state=42)
grid=gscv(model,params,cv=5,scoring="neg_root_mean_squared_error",n_jobs=-1)

grid.fit(prepared_train_data, train_labels)

best_model=grid.best_estimator_
print(best_model)

print("Best parameters:", grid.best_params_)
predictions = best_model.predict(prepared_test_data)

print("Tuned RMSE:", rmse(test_labels, predictions))


#Training ml on entire data and push it for production
data_labels=data["median_house_value"]
data.drop("median_house_value",inplace=True,axis=1)

final_model = pl([
    ("preprocess", full_pl),
    ("model", best_model)
])

final_model.fit(data, data_labels) 
