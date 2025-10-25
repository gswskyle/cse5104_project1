import pandas as pd
import numpy as np

file_path = "Concrete_Data.csv"

d = pd.read_csv(file_path)

#x_col = ""
y_col = ""

for c in d.columns:
    if "compressive strength" in c.lower():
        y_col = c
    # if "cement" in c.lower():
    #     x_col = c
x_cols = [c for c in d.columns if c != y_col]

test_d = d.iloc[500:630].copy()
train_d = pd.concat([d.iloc[:500], d.iloc[630:]]).copy()

x = d[x_cols].to_numpy(dtype=float)
y = d[y_col].to_numpy(dtype=float)
x_test  = test_d[x_cols].to_numpy(dtype=float)
x_train = train_d[x_cols].to_numpy(dtype=float)
y_test  = test_d[y_col].to_numpy(dtype=float)
y_train = train_d[y_col].to_numpy(dtype=float)

print("y_col:", y_col)
print("x_col:", x_cols)

def standardize(x):
    md = np.mean(x)
    sd = np.std(x)
    return (x - md) / sd

# x = standardize(x)
# x_test = standardize(x_test)
# x_train = standardize(x_train)

# x = [[3, 4, 4], [4, 2, 1], [10, 2, 5], [3, 4, 5], [11, 1, 1]]
# y = [3, 2, 8, 4 ,5]
m = [0, 0, 0, 0, 0, 0, 0, 0]
b = np.mean(y_train)
alpha = 0.0000001
n = len(x)
nm = len(m)
m_sum = [0, 0, 0, 0, 0, 0, 0, 0]
b_sum = 0

for i in range(n):
    #fx = m * x[i] + b
    fx = sum(m[j] * x[i][j] for j in range(nm)) + b
    for j in range(nm):
        m_sum[j] += -2.0 * x[i][j] * (y[i] - fx)
    b_sum += -2.0 * (y[i] - fx)
    # m_sum += -2 * x[i] * (y[i] - fx)
    # b_sum += -2 * (y[i] - fx)
for i in range(nm):
    m[i] = m[i] - alpha * (m_sum[i] / n)
b = b - alpha * (b_sum / n)

# m = m - alpha * (m_sum / n)
# b = b - alpha * (b_sum / n)

def MSE(x, y, m, b):
    y_pred = x @ m + b
    return np.mean((y - y_pred) ** 2)

mse_train = MSE(x_train, y_train, m, b)
mse_test = MSE(x_test, y_test, m, b)

def VE(y, mse):
    ssm = np.mean((y - np.mean(y)) ** 2)
    return 1 - (mse / ssm)

ve_train = VE(y_train, mse_train)
ve_test = VE(y_test, mse_test)

print(m, b, mse_train, ve_train, mse_test, ve_test)