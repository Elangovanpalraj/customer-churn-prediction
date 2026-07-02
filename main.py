from fastapi import FastAPI
import pickle
import pandas as pd

app = FastAPI()

# Model மற்றும் Columns Load பண்ணு
with open('src/churn_model.pkl', 'rb') as file:
    model = pickle.load(file)

with open('src/model_columns.pkl', 'rb') as file:
    model_columns = pickle.load(file)

@app.get("/")
def home():
    return {"message": "Customer Churn Prediction API"}

@app.post("/predict")
def predict(data: dict):
    # Input data-ஐ DataFrame ஆ மாத்து
    input_df = pd.DataFrame([data])
    
    # Model expect பண்ற column order-க்கு match பண்ணு
    input_df = input_df.reindex(columns=model_columns, fill_value=0)
    
    # Prediction பண்ணு
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]
    
    return {
        "churn_prediction": int(prediction),
        "churn_probability": round(float(probability), 2),
        "result": "Customer will Churn" if prediction == 1 else "Customer will Stay"
    }