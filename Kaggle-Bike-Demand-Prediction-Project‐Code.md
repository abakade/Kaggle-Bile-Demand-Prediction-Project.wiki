Welcome to the Kaggle-Bile-Demand-Prediction-Project wiki!
pd.set_option('display.width', None)
pd.set_option('display.max_columns', None)

# Libraries
# Importing Libraries

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import math

# Read the Dataset

bikes = pd.read_csv('hour.csv')

# Prelim Analyis and Feature Selection

bikes_prep = bikes.copy()
bikes_prep = bikes_prep.drop(['index', 'date', 'casual', 'registered'], axis=1)

# Shape
bikes.shape
bikes_prep.shape

# Checking missing data

bikes_prep.isnull().sum()

# visualising data

bikes_prep.hist(rwidth=1.0)
plt.tight_layout()

# Visualising the continous features VS demand
# Using Scatter plots

plt.subplot(2,2,1)
plt.title('Temp vs Demand')
plt.scatter(bikes_prep['temp'], bikes_prep['demand'], s=2, c='g')

plt.subplot(2,2,2)
plt.title('aTemp vs Demand')
plt.scatter(bikes_prep['atemp'], bikes_prep['demand'], s=2, c='b')

plt.subplot(2,2,3)
plt.title('humidity vs Demand')
plt.scatter(bikes_prep['humidity'], bikes_prep['demand'], s=2, c='m')

plt.subplot(2,2,4)
plt.title('Windspeed vs Demand')
plt.scatter(bikes_prep['windspeed'], bikes_prep['demand'], s=2, c='c')
plt.tight_layout()


# plot the categorical features vs Demand

# create a of unique season values
cat_list = bikes_prep['season'].unique()

# Create average demand per season using groupby

cat_average = bikes_prep.groupby('season').mean()['demand']

plt.bar(cat_list, cat_average)


# Visualising the continous features VS demand
# Using Bar plots

colors = ['g', 'b', 'm', 'r']
plt.subplot(3,3,1)
plt.title('Ave. Demand per Season')
cat_list = bikes_prep['season'].unique()
cat_average = bikes_prep.groupby('season').mean()['demand']
plt.bar(cat_list, cat_average, color=colors)

plt.subplot(3,3,2)
plt.title('Ave. Demand per month')
cat_list = bikes_prep['month'].unique()
cat_average = bikes_prep.groupby('month').mean()['demand']
plt.bar(cat_list, cat_average, color=colors)

plt.subplot(3,3,3)
plt.title('Ave. Demand per Holiday')
cat_list = bikes_prep['holiday'].unique()
cat_average = bikes_prep.groupby('holiday').mean()['demand']
plt.bar(cat_list, cat_average, color=colors)

plt.subplot(3,3,4)
plt.title('Ave. Demand per Weekday')
cat_list = bikes_prep['weekday'].unique()
cat_average = bikes_prep.groupby('weekday').mean()['demand']
plt.bar(cat_list, cat_average, color=colors)

plt.subplot(3,3,5)
plt.title('Ave. Demand per Year')
cat_list = bikes_prep['year'].unique()
cat_average = bikes_prep.groupby('year').mean()['demand']
plt.bar(cat_list, cat_average, color=colors)

plt.subplot(3,3,6)
plt.title('Ave. Demand per Workingday')
cat_list = bikes_prep['workingday'].unique()
cat_average = bikes_prep.groupby('workingday').mean()['demand']
plt.bar(cat_list, cat_average, color=colors)

plt.subplot(3,3,7)
plt.title('Average Demand per Hour')
cat_list = bikes_prep['hour'].unique()
cat_average = bikes_prep.groupby('hour').mean()['demand']
plt.bar(cat_list, cat_average, color=colors)

plt.subplot(3,3,8)
plt.title('Ave. Demand per Weather')
cat_list = bikes_prep['weather'].unique()
cat_average = bikes_prep.groupby('weather').mean()['demand']
plt.bar(cat_list, cat_average, color=colors)
plt.tight_layout()

# Check for Outliner
print(bikes_prep['demand'].describe())
bikes_prep['demand'].quantile([0.05, 0.1, 0.15, 0.9, 0.95, 0.99])


# Using Correlation Coefficient Matrix corr to Check Multiple Linear Regression Assumptions
correlation = bikes_prep[['temp', 'atemp', 'humidity', 'windspeed', 'demand']].corr()
print(correlation)


bikes_prep = bikes_prep.drop(['atemp', 'windspeed', 'weekday', 'year', 'workingday'], axis=1)

bikes_prep.info()

# Check the autocorrelation in demand using acorr
df1 = pd.to_numeric(bikes_prep['demand'], downcast='float')

plt.acorr(df1, maxlags=12)

# create and Modify New Feature
# Log Normalise the feature 'demand'

df1 = bikes_prep['demand']
df2 = np.log(df1)

plt.figure()
plt.title('demand')
df1.hist(rwidth=0.9, bins=20)

plt.figure()
plt.title('log demand')
df2.hist(rwidth=0.9, bins=20)
plt.tight_layout()


bikes_prep.head()

bikes_prep['demand'] = np.log(bikes_prep['demand'])

bikes_prep.head()


# Autocorrelation in the demand column
t_1 = bikes_prep['demand'].shift(+1).to_frame()
t_1.columns = ['t-1']

t_2 = bikes_prep['demand'].shift(+2).to_frame()
t_2.columns = ['t-2']

t_3 = bikes_prep['demand'].shift(+3).to_frame()
t_3.columns = ['t-3']

bikes_prep_lag = pd.concat([bikes_prep, t_1, t_2, t_3], axis=1)

bikes_prep_lag.head()

bikes_prep_lag = bikes_prep_lag.dropna()

bikes_prep_lag.head()

#Creating Dummy Variables

bikes_prep_lag.dtypes

bikes_prep_lag['season'] = bikes_prep_lag['season'].astype('category')
bikes_prep_lag['month'] = bikes_prep_lag['month'].astype('category')
bikes_prep_lag['hour'] = bikes_prep_lag['hour'].astype('category')
bikes_prep_lag['holiday'] = bikes_prep_lag['holiday'].astype('category')
bikes_prep_lag['weather'] = bikes_prep_lag['weather'].astype('category')

bikes_prep_lag = pd.get_dummies(bikes_prep_lag, drop_first=True)

bikes_prep_lag.head()


# Split the X and Y dataset into training and testing set
# Create the train and test using the tr_size

from sklearn.model_selection import train_test_split

Y = bikes_prep_lag[['demand']]
X = bikes_prep_lag.drop(['demand'], axis=1)


# Create the size for 70% of the data
tr_size = (0.7*len(X))
tr_size = int(tr_size)

X_train = X.values[0 : tr_size]
X_test = X.values[tr_size : len(X)]

Y_train = Y.values[0:tr_size]
Y_test = Y.values[tr_size:len(Y)]

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.4, random_state=12)


# Fit and Score the model
# Prediction using Multiple Regression
from sklearn.linear_model import LinearRegression

std_reg = LinearRegression()
std_reg.fit(X_train, Y_train)

r2_train = std_reg.score(X_train, Y_train)
r2_test = std_reg.score(X_test, Y_test)

print(r2_test)
print(r2_train)


# Create Y Prediction
Y_predict = std_reg.predict(X_test)
print(Y_predict)


from sklearn.metrics import mean_squared_error
rmse = math.sqrt(mean_squared_error(Y_test, Y_predict))
print(rmse)