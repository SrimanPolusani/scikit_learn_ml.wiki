<img align="middle" width="377" alt="linear_result" src="https://github.com/SrimanPolusani/scikit_learn_ml/blob/master/ai.png?raw=true"><img align="middle" width="400" alt="logistic_result" src="https://github.com/SrimanPolusani/scikit_learn_ml/blob/master/logistic_pred.png?raw=true">

# Tools Used
* Frameworks & Modules: Scikit-learn, Numpy, Plotly, Pandas
* Programming Language: Python 3

# Code
```Python
import numpy as np
from numpy.linalg import det
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import plotly.express as px
import plotly.graph_objects as go

# Convert CSV into Pandas DataFrame
abalone_data = pd.read_csv('./abalone.csv')
abalone_data = abalone_data.rename(columns={7: 'ColumnName'})
print(abalone_data)

# Split abalone_data into X_train and y_train
X = abalone_data.iloc[:, :7]
y = abalone_data.iloc[:, 7]

print(X)
print(y)
```

```Python
# <---------------------------- Question 'A' ---------------------------->
# Initialize two lists to store the MSE values
train_mse_null = []
test_mse_null = []

# Building 20 models with random splits [random_state=None] in order to calculate average train and test MSE
for _ in range(20):
    # Splitting the train and test data
    X_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=None)
    y_mean = np.mean(y_train)
    mse_train_null = mean_squared_error(
        y_train, np.full_like(
            y_train, y_mean
        )  # Fill all y values will the mean of y_train
    )  # Calculate MSE against y_train

    # Repeat the same for y_test data
    mse_test_null = mean_squared_error(
        y_test, np.full_like(
            y_test, y_mean
        )
    )
    train_mse_null.append(mse_train_null)
    test_mse_null.append(mse_test_null)
avg_train_mse_null = np.mean(train_mse_null)
avg_test_mse_null = np.mean(test_mse_null)
print("<---------------- NULL MODEL ---------------->")
print("The Avg MSE of Training Data for null model is : {}".format(avg_train_mse_null))
print("The Avg MSE of Test Data for null model is : {}\n".format(avg_test_mse_null))
```

```Python
# <---------------------------- Question 'B' ---------------------------->
# Initialize lists to store the MSE and R^2 values
train_r2_ridge = []
test_r2_ridge = []
train_mse_ridge = []
test_mse_ridge = []
log_det_list = []

for _ in range(20):
    ridge_model = Ridge(alpha=0.001)
    X_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=None)
    ridge_model.fit(X_train, y_train)

    # Predictions for training and test data
    y_train_pred = ridge_model.predict(X_train)
    y_test_pred = ridge_model.predict(x_test)

    # Mean Squared Error and R^2
    mse_train_ridge = mean_squared_error(y_train, y_train_pred)
    mse_test_ridge = mean_squared_error(y_test, y_test_pred)
    r2_train_ridge = r2_score(y_train, y_train_pred)
    r2_test_ridge = r2_score(y_test, y_test_pred)

    # Logarithm of Determinant of XT X + λI
    X_train_t = X_train.T
    x_trans_x = np.dot(X_train_t, X_train)
    I_p = np.eye(x_trans_x.shape[0])
    lambda_Ip = 0.001 * I_p
    log_det = np.log(det(x_trans_x + lambda_Ip))

    # Append all the values
    train_r2_ridge.append(r2_train_ridge)
    test_r2_ridge.append(r2_test_ridge)
    train_mse_ridge.append(mse_train_ridge)
    test_mse_ridge.append(mse_test_ridge)
    log_det_list.append(log_det)

# Compute mean and standard deviation of R^2 and MSE on both training and testing data
# < ----- MEAN ----->
avg_r2_train_ridge = np.mean(train_r2_ridge)
avg_r2_test_ridge = np.mean(test_r2_ridge)
avg_mse_train_ridge = np.mean(train_mse_ridge)
avg_mse_test_ridge = np.mean(test_mse_ridge)
avg_log_det_ridge = np.mean(log_det_list)

# < ----- STANDARD DEVIATION ----->
std_r2_train_ridge = np.std(train_r2_ridge)
std_r2_test_ridge = np.std(test_r2_ridge)
std_mse_train_ridge = np.std(train_mse_ridge)
std_mse_test_ridge = np.std(test_mse_ridge)
std_log_det_ridge = np.std(log_det_list)

print("<---------------- RIDGE MODEL ---------------->")
print("The Avg Training R^2: {}".format(avg_r2_train_ridge))
print("The Avg Testing R^2: {}".format(avg_r2_test_ridge))
print("The Avg Training MSE  of  Data for Ridge model is : {}".format(avg_mse_train_ridge))
print("The Avg Testing MSE: {}\n".format(avg_mse_test_ridge))

print("The Std Training R^2: {}".format(std_r2_train_ridge))
print("The Std Testing R^2: {}".format(std_r2_test_ridge))
print("The Std Training MSE: {}".format(std_mse_train_ridge))
print("The Std Testing MSE: {}\n".format(std_mse_test_ridge))

print("The Avg Log Det: {}".format(avg_log_det_ridge))
print("The Std Log Det: {}".format(std_log_det_ridge))
```

```Python
# |<---------------------------- Question 'C' & 'D'---------------------------->|
def model_evaluator(model, X, y, num_of_splits, output_lists: bool, calculate_r2: bool):
    # Initialize two lists to store the MSE values
    train_mse_list = []
    test_mse_list = []
    train_r2_list = []
    test_r2_list = []

    # Building models with random splits [random_state=None] in order to calculate average train and test MSE
    for _ in range(num_of_splits):
        # Split the data into 9/10 and 1/10
        X_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=None)
        model.fit(X_train, y_train)

        # Make predict with the model
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(x_test)

        # Find Mean Squared Error of the predictions against y_train and y_test
        mse_train = mean_squared_error(y_train, y_train_pred)
        mse_test = mean_squared_error(y_test, y_test_pred)

        # Find R^2
        r2_train = r2_score(y_train, y_train_pred)
        r2_test = r2_score(y_test, y_test_pred)

        # Append all the values
        train_mse_list.append(mse_train)
        test_mse_list.append(mse_test)
        train_r2_list.append(r2_train)
        test_r2_list.append(r2_test)

    avg_train_mse = sum(train_mse_list) / num_of_splits
    avg_test_mse = sum(test_mse_list) / num_of_splits

    if output_lists and calculate_r2:
        avg_train_r2 = sum(train_r2_list) / num_of_splits
        avg_test_r2 = sum(test_r2_list) / num_of_splits
        return avg_train_mse, avg_test_mse, avg_train_r2, avg_test_r2, train_mse_list, test_mse_list, train_r2_list, test_r2_list

    # Return the Average MSE of Training and Testing dataset
    return sum(train_mse_list) / num_of_splits, sum(test_mse_list) / num_of_splits
```

```Python
# <---------------------------- Question 'C' ---------------------------->
avg_tr_mse_dtr = []
avg_test_mse_dtr = []
avg_tr_r2_dtr = []
avg_test_r2_dtr = []
v = np.var(y)
for i in range(1, 8):  # excluding 0 and 8
    train_mse_dtr = []
    test_mse_dtr = []
    decision_tree_model = DecisionTreeRegressor(max_depth=i)
    avg_mse_train_dtr, avg_mse_test_dtr = model_evaluator(
        decision_tree_model, X, y, num_of_splits=20, output_lists=False, calculate_r2=False
    )

    # Compute R^2 of both training and testing dataset
    avg_r2_train_dtr = 1 - (avg_mse_train_dtr / v)
    avg_r2_test_dtr = 1 - (avg_mse_test_dtr / v)

    # Append all values
    avg_tr_mse_dtr.append(avg_mse_train_dtr)
    avg_test_mse_dtr.append(avg_mse_test_dtr)
    avg_tr_r2_dtr.append(avg_r2_train_dtr)
    avg_test_r2_dtr.append(avg_r2_test_dtr)

depths = range(1, 8)
depths_list = []
for depth in depths:
    depths_list.append(depth)

# Use Plotly to visualize Train and Test R^2 Vs Tree Depth 'WITH LINE'
trace_train = go.Scatter(x=depths_list, y=avg_tr_r2_dtr, mode='lines', name='Average Training R^2')
trace_test = go.Scatter(x=depths_list, y=avg_test_r2_dtr, mode='lines', name='Avg Test R^2')
fig = go.Figure(data=[trace_train, trace_test])
fig.add_shape(type='line', x0=0, x1=7, y0=avg_test_mse_null, y1=avg_test_mse_null, line=dict(color="red", width=2, dash="dash"))
fig.update_layout(xaxis_title_text='Tree Depths', yaxis_title_text='Avg R^2',
                  title='Average Train and Test R^2 Vs Tree Depth')
fig.show()

# Use Plotly to visualize Train and Test R^2 Vs Tree Depth 'WITHOUT LINE'
trace_train = go.Scatter(x=depths_list, y=avg_tr_r2_dtr, mode='lines', name='Average Training R^2')
trace_test = go.Scatter(x=depths_list, y=avg_test_r2_dtr, mode='lines', name='Avg Test R^2')
fig = go.Figure(data=[trace_train, trace_test])
fig.update_layout(xaxis_title_text='Tree Depths', yaxis_title_text='Avg R^2',
                  title='Average Train and Test R^2 Vs Tree Depth')
fig.show()

# Use Plotly to visualize Train and Test MSE Vs Tree Depth
trace_train = go.Scatter(x=depths_list, y=avg_tr_mse_dtr, mode='lines', name='Average Training MSE')
trace_test = go.Scatter(x=depths_list, y=avg_test_mse_dtr, mode='lines', name='Avg Test MSE')
fig = go.Figure(data=[trace_train, trace_test])
fig.update_layout(xaxis_title_text='Tree Depths', yaxis_title_text='Avg R^2',
                  title='Average Train and Test MSE Vs Tree Depth')
fig.show()
```

```Python
# <---------------------------- Question 'D' ---------------------------->
avg_tr_mse_rft = []
avg_test_mse_rft = []
avg_tr_r2_rft = []
avg_test_r2_rft = []
k_values = [10, 30, 100, 300]
print("<---------------- RANDOM FORESTS ---------------->")
for k in k_values:
    random_forest_model = RandomForestRegressor(n_estimators=k)
    avg_mse_train_rft, avg_mse_test_rft, avg_r2_train_rft, avg_r2_test_rft, \
    train_mse_list, test_mse_list, train_r2_list, test_r2_list = model_evaluator(
        random_forest_model, X, y,
        num_of_splits=20,
        output_lists=True,
        calculate_r2=True
    )

    # Calculate Standard Deviation of R^2 and MSE Values
    std_tr_mse_rft = np.std(train_mse_list)
    std_test_mse_rft = np.std(test_mse_list)
    std_tr_r2_rft = np.std(train_r2_list)
    std_test_r2_rft = np.std(test_r2_list)

    print("<---------------- For K value: {} ---------------->".format(k))
    print("Avg Training MSE: {}; Avg Testing MSE: {}".format(avg_mse_train_rft, avg_mse_test_rft))
    print("Avg Training R^2: {}; Avg Testing R^2: {}".format(avg_r2_train_rft, avg_r2_test_rft))
    print("Std for Training MSE: {}; Std for Testing MSE: {}".format(std_tr_mse_rft, std_test_mse_rft))
    print("Std for Training R^2: {}; Std for Testing MSE: {}\n".format(std_tr_r2_rft, std_test_r2_rft))
```