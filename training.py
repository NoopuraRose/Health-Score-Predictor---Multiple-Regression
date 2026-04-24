# library imports
import pandas as pd 
from sklearn.linear_model import LinearRegression
import joblib

# data set reading
mydata = pd.read_csv("synthetic_health_data.csv")
x = mydata[["Age", "Exercise_Frequency", "Diet_Quality", "Sleep_Hours", "Smoking_Status", "Alcohol_Consumption"]]
y = mydata[["Health_Score"]]

# model creation and training
model = LinearRegression()
model.fit(x,y)

cf = model.coef_
print("Coefficient = ", cf)
intercept = model.intercept_
print("Intercept = ", intercept)

# save the model
joblib.dump(model, "synthetic_health_model.pkl")
print("Model has successfully been created.")