import joblib

model = joblib.load("synthetic_health_model.pkl")

# predicting new value
age = int(input("Enter age:"))
exercise_frequency = int(input("Enter exercise frequency:"))
diet_quality = int(input("Enter diet quality:"))
sleep_hours = int(input("Enter hours of sleep:"))
smoking_status = int(input("Enter smoking status:"))
alcohol_consumption = int(input("Enter alcohol consumption:"))

new_health_score = model.predict([[age, exercise_frequency, diet_quality, sleep_hours, smoking_status, alcohol_consumption]])
print("Predicted health score = ", new_health_score)