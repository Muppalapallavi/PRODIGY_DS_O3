import pandas as pd
from sklearn.tree import DecisionTreeClassifier
df = pd.read_csv("bank.csv", sep=";")
df = pd.get_dummies(df, drop_first=True)
X = df.drop("y_yes", axis=1)
y = df["y_yes"]
model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)
prediction = model.predict(X.head())
print("Predictions:", prediction)