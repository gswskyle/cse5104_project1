import pandas as pd
import statsmodels.api as sm
import numpy as np

# --- Load and split the data ---
file_path = "Concrete_Data.csv"
d = pd.read_csv(file_path)

y_col = ""

for c in d.columns:
    if "compressive strength" in c.lower():
        y_col = c

x_cols = [c for c in d.columns if c != y_col]

test_d = d.iloc[500:630].copy()
train_d = pd.concat([d.iloc[:500], d.iloc[630:]]).copy()

x = d[x_cols].to_numpy(dtype=float)
y = d[y_col].to_numpy(dtype=float)
x_test  = test_d[x_cols].to_numpy(dtype=float)
x_train = train_d[x_cols].to_numpy(dtype=float)
y_test  = test_d[y_col].to_numpy(dtype=float)
y_train = train_d[y_col].to_numpy(dtype=float)

def standardize(x):
    md = np.mean(x)
    sd = np.std(x)
    return (x - md) / sd

x = standardize(x)
x_test = standardize(x_test)
x_train = standardize(x_train)

x_test_const  = sm.add_constant(x_test)

# x_train_log = np.log(x_train + 1)
x_train_const = sm.add_constant(x_train)

model = sm.OLS(y_train, x_train_const)
results = model.fit()

print(results.summary())
print(results.pvalues)

y_test_pred  = results.predict(x_test_const)
y_train_pred = results.predict(x_train_const)

mse_train = ((y_train - y_train_pred) ** 2).mean()
mse_test  = ((y_test - y_test_pred) ** 2).mean()
ve_train  = 1 - mse_train / ((y_train - y_train.mean()) ** 2).mean()
ve_test   = 1 - mse_test / ((y_test - y_test.mean()) ** 2).mean()

print(f"Train MSE = {mse_train:.2f}, VE = {ve_train:.2f}")
print(f"Test MSE = {mse_test:.2f}, VE = {ve_test:.2f}")