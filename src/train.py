import pandas as pd
import joblib
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import os
import json


with open('params.yaml') as f:
    params = yaml.safe_load(f)

os.makedirs('model', exist_ok=True)

# Load data
input_path = 'data/house_data_clean.csv'
df = pd.read_csv(input_path)
if 'price' not in df.columns:
    raise ValueError("'price' column not found in training data")

X = df.drop('price', axis=1)
y = df['price']

# Save feature columns for the serving app
columns = X.columns.tolist()
with open('model/columns.json', 'w') as f:
    json.dump(columns, f)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=params['test_size'], random_state=params['random_seed']
)

model = RandomForestRegressor(
    n_estimators=params['n_estimators'],
    max_depth=params['max_depth'],
    random_state=params['random_seed']
)
model.fit(X_train, y_train)

joblib.dump(model, 'model/model.pkl')

# Evaluate
preds = model.predict(X_test)
mse = mean_squared_error(y_test, preds)
with open('model/metrics.json', 'w') as f:
    json.dump({'mse': mse}, f)
