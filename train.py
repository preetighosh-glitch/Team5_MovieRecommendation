import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression 

df = pd.read_csv('titanic.csv')
print("--- RAW DATA ---")
print(df.head())
print(df.columns)
print(df.isnull().sum())
df = df.fillna(0)
print(df)

le = LabelEncoder()
df['Survived'] = le.fit_transform(df['Survived'])
print("--- CLEAN DATA ---")
print(df.head())
x = df.drop('PassengerId',axis = 1)
y = df['Survived']

print(x.shape)
print(y.shape)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)
print("Training Data Size:", x_train.shape)
print("Testing Data Size:", x_test.shape)

model = LinearRegression()
model.fit(x_train,y_train)
print("Model Trained Successfully")

predictions = model.predict(x_test)
from sklearn.metrics import accuracy_score, mean_squared_error
predictions = model.predict(x_test)
predictions = (predictions > 0.5).astype(int)

print("Accuracy:", accuracy_score(y_test, predictions))