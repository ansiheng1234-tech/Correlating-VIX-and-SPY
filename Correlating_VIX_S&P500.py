import yfinance as yf
from datetime import date 
from dateutil.relativedelta import relativedelta
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression



#pull data of SPY and VIX index of past 30 years
end_date = date.today()
start_date = end_date - relativedelta(years = 30)

#pull data of adjusted close price, round to 0.1
df_SPY = yf.download('SPY', start= start_date, end = end_date)[['Close']]
df_VIX = yf.download('^VIX', start= start_date, end = end_date)[['Close']]
df_SPY.columns = ['SPY']
df_VIX.columns = ['VIX']
df = df_SPY.join(df_VIX).dropna()

#making data log-return to avoid scaling issues
df['SPY_log_ret'] = np.log(df['SPY'] / df['SPY'].shift(1))
df['VIX_log_ret'] = np.log(df['VIX'] / df['VIX'].shift(1))
df = df.dropna()



#making graph with seaborn
#graph of past 2000 days' data
num_days = 2000
data = df.tail(num_days).copy()
fig,myAx = plt.subplots(1, 2, figsize = (16, 8), sharey = False)
ax = myAx[0]
ax.grid(True)
sns.regplot(data= data, x= 'SPY_log_ret', y='VIX_log_ret', ax= ax)
ax.set_title(f"SPY vs VIX Log Returns on {num_days} Days")
ax.set_xlabel("SPY log-return")
ax.set_ylabel('VIX log-return')

#graph of past 100 days' data
num_days = 100
data = df.tail(num_days).copy()
ax = myAx[1]
sns.regplot(data= data, x= 'SPY_log_ret', y='VIX_log_ret', ax= ax)
ax.grid(True)
ax.set_title(f"SPY vs VIX Log Return on {num_days} Days")
ax.set_xlabel("SPY log-return")
ax.set_ylabel('VIX log-return')


#fit the data into the linear regression modeL
num_days = 100
data = df.tail(num_days).copy()
X = data["SPY_log_ret"].to_numpy().reshape(-1, 1)  
y = data["VIX_log_ret"].to_numpy()              
model = LinearRegression()
model.fit(X, y)
slope = model.coef_[0]   
intercept = model.intercept_ 
r2 = model.score(X, y)
print(f"VIX_log_ret = {slope:.6f} * SPY_log_ret + {intercept:.6f}")
print(f"R^2 : {r2:.6f}")



plt.show()