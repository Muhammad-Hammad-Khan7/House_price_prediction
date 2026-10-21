#!/usr/bin/env python
# coding: utf-8

# # Part 1: Data Preprocessing

# Dataset: https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data?select=train.csv

# ## Importing the libraries and dataset

# In[ ]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# In[ ]:


dataset = pd.read_csv('/content/train.csv')

# ## Data exploration

# In[ ]:


dataset.head()

# In[ ]:


dataset.shape

# In[ ]:


dataset.columns

# In[ ]:


dataset.info()

# In[ ]:


# statistical summary
dataset.describe()

# In[ ]:


# Numerical columns
dataset.select_dtypes(include=['int64', 'float64']).columns

# In[ ]:


len(dataset.select_dtypes(include=['int64', 'float64']).columns)

# In[ ]:


# categorical columns
dataset.select_dtypes(include='object').columns

# In[ ]:


len(dataset.select_dtypes(include='object').columns)

# ## Dealing with null values

# In[ ]:


dataset.isnull().values.any()

# In[ ]:


dataset.isnull().values.sum()

# In[ ]:


dataset.isnull().sum()

# In[ ]:


# columns with null values
dataset.columns[dataset.isnull().any()]

# In[ ]:


len(dataset.columns[dataset.isnull().any()])

# In[ ]:


# null values with heatmap
plt.figure(figsize=(16,9))
sns.heatmap(dataset.isnull())
plt.show()

# In[ ]:


dataset.shape

# In[ ]:


null_percent = dataset.isnull().sum() / dataset.shape[0] * 100

# (missing values / total values) * 100

# In[ ]:


null_percent

# In[ ]:


# columns to drop (more than 50% null values)
cols_to_drop = null_percent[null_percent > 50].keys()

# In[ ]:


cols_to_drop

# In[ ]:


dataset = dataset.drop(columns=['Alley', 'PoolQC', 'Fence', 'MiscFeature'])

# In[ ]:


dataset.shape

# In[ ]:


# columns with null values
dataset.columns[dataset.isnull().any()]

# In[ ]:


len(dataset.columns[dataset.isnull().any()])

# **Add columns mean to numerical columns**

# In[ ]:


# Numerical Columns
# 'LotFrontage', 'MasVnrArea', 'GarageYrBlt'

# In[ ]:


dataset['LotFrontage'] = dataset['LotFrontage'].fillna(dataset['LotFrontage'].mean())
dataset['MasVnrArea'] = dataset['MasVnrArea'].fillna(dataset['MasVnrArea'].mean())
dataset['GarageYrBlt'] = dataset['GarageYrBlt'].fillna(dataset['GarageYrBlt'].mean())

# In[ ]:


len(dataset.columns[dataset.isnull().any()])

# **Add columns mode to categorical columns**

# In[ ]:


dataset.select_dtypes(include='object').columns

# In[ ]:


dataset.columns[dataset.isnull().any()]

# In[ ]:


len(dataset.columns[dataset.isnull().any()])

# In[ ]:


dataset['MasVnrType'] = dataset['MasVnrType'].fillna(dataset['MasVnrType'].mode()[0])
dataset['BsmtQual'] = dataset['BsmtQual'].fillna(dataset['BsmtQual'].mode()[0])
dataset['BsmtCond'] = dataset['BsmtCond'].fillna(dataset['BsmtCond'].mode()[0])
dataset['BsmtExposure'] = dataset['BsmtExposure'].fillna(dataset['BsmtExposure'].mode()[0])
dataset['BsmtFinType1'] = dataset['BsmtFinType1'].fillna(dataset['BsmtFinType1'].mode()[0])
dataset['BsmtFinType2'] = dataset['BsmtFinType2'].fillna(dataset['BsmtFinType2'].mode()[0])
dataset['Electrical'] = dataset['Electrical'].fillna(dataset['Electrical'].mode()[0])
dataset['FireplaceQu'] = dataset['FireplaceQu'].fillna(dataset['FireplaceQu'].mode()[0])
dataset['GarageType'] = dataset['GarageType'].fillna(dataset['GarageType'].mode()[0])
dataset['GarageFinish'] = dataset['GarageFinish'].fillna(dataset['GarageFinish'].mode()[0])
dataset['GarageQual'] = dataset['GarageQual'].fillna(dataset['GarageQual'].mode()[0])
dataset['GarageCond'] = dataset['GarageCond'].fillna(dataset['GarageCond'].mode()[0])

# In[ ]:


len(dataset.columns[dataset.isnull().any()])

# In[ ]:


dataset.isnull().values.any()

# ## Distplot

# In[ ]:


# distplot of the target variable

plt.figure(figsize=(16,9))
bar = sns.distplot(dataset['SalePrice'])
bar.legend(["Skewness: {:.2f}".format(dataset['SalePrice'].skew())])
plt.show()

# ## Correlation matrix

# In[ ]:


dataset_2 = dataset.drop(columns='SalePrice')

# In[ ]:


dataset_2.shape

# In[ ]:


dataset_2.corrwith(dataset['SalePrice']).plot.bar(
    figsize=(16,9), title='Correlated with SalePrice', grid=True
)

# In[ ]:


# heatmap
plt.figure(figsize=(25, 25))
ax = sns.heatmap(data=dataset.corr(), cmap='coolwarm', annot=True, linewidths=2)

# In[ ]:


high_corr = dataset.corr()

# In[ ]:


high_corr_features = high_corr.index[abs(high_corr['SalePrice']) > 0.5]

# In[ ]:


high_corr_features

# In[ ]:


len(high_corr_features)

# In[ ]:


# heatmap
plt.figure(figsize=(16,9))
ax = sns.heatmap(data=dataset[high_corr_features].corr(), cmap='coolwarm', annot=True, linewidths=2)

# ## Dealing with the categorical values

# In[ ]:


dataset.shape

# In[ ]:


# categorical columns
dataset.select_dtypes(include='object').columns

# In[ ]:


len(dataset.select_dtypes(include='object').columns)

# In[ ]:


dataset = pd.get_dummies(data=dataset, drop_first=True)

# In[ ]:


dataset.shape

# In[ ]:


# categorical columns
dataset.select_dtypes(include='object').columns

# In[ ]:


len(dataset.select_dtypes(include='object').columns)

# ## Splitting the dataset

# In[ ]:


# independ variables / matrix of features
x = dataset.drop(columns='SalePrice')

# In[ ]:


# target variable / dependent variable
y = dataset['SalePrice']

# In[ ]:


from sklearn.model_selection import train_test_split

# In[ ]:


x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0)

# In[ ]:


x_train.shape

# In[ ]:


y_train.shape

# In[ ]:


x_test.shape

# In[ ]:


y_test.shape

# ## Feature scaling

# In[ ]:


from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
x_train = sc.fit_transform(x_train)
x_test = sc.transform(x_test)

# In[ ]:


x_train

# In[ ]:


x_test

# # Part 2: Building the model

# ## 1) Multiple linear regression

# In[ ]:


from sklearn.linear_model import LinearRegression
regressor_mlr = LinearRegression()
regressor_mlr.fit(x_train, y_train)

# In[ ]:


y_pred = regressor_mlr.predict(x_test)

# In[ ]:


from sklearn.metrics import r2_score

# In[ ]:


r2_score(y_test, y_pred)

# ## 2) Random forest regression

# In[ ]:


from sklearn.ensemble import RandomForestRegressor
regressor_rf = RandomForestRegressor()
regressor_rf.fit(x_train, y_train)

# In[ ]:


y_pred = regressor_rf.predict(x_test)

# In[ ]:


from sklearn.metrics import r2_score
r2_score(y_test, y_pred)

# ## 3) XGBoost regression

# In[ ]:


from xgboost import XGBRFRegressor
regressor_xgb = XGBRFRegressor()
regressor_xgb.fit(x_train, y_train)

# In[ ]:


y_pred = regressor_xgb.predict(x_test)

# In[ ]:


from sklearn.metrics import r2_score
r2_score(y_test, y_pred)

# # Part 3: Hyper parameter tuning

# In[ ]:


from sklearn.model_selection import RandomizedSearchCV

# In[ ]:


parameters = {
    'n_estimators':[200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000],
    'max_depth':[10, 20, 30, 40, 50, 60, 70, 80, 90, 100, None],
    'min_samples_split':[2, 5, 10],
    'min_samples_leaf':[1, 2, 4],
    'max_features':['auto', 'sqrt'],
    'bootstrap':[True, False]
}

# In[ ]:


parameters

# In[ ]:


random_cv = RandomizedSearchCV(estimator=regressor_rf, param_distributions=parameters, n_iter=50, cv=5,
                               verbose=2, n_jobs=-1, random_state=0)

# In[ ]:


random_cv.fit(x_train, y_train)

# In[ ]:


random_cv.best_estimator_

# In[ ]:


random_cv.best_params_

# # Part 4: Final model (Random forest regressor)

# In[ ]:


from sklearn.ensemble import RandomForestRegressor
regressor = RandomForestRegressor(bootstrap=False, ccp_alpha=0.0, criterion='mse',
                      max_depth=50, max_features='sqrt', max_leaf_nodes=None,
                      max_samples=None, min_impurity_decrease=0.0,
                      min_impurity_split=None, min_samples_leaf=1,
                      min_samples_split=2, min_weight_fraction_leaf=0.0,
                      n_estimators=1200, n_jobs=None, oob_score=False,
                      random_state=None, verbose=0, warm_start=False)
regressor.fit(x_train, y_train)

# In[ ]:


y_pred = regressor.predict(x_test)

# In[ ]:


from sklearn.metrics import r2_score
r2_score(y_test, y_pred)
