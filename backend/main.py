# Import dependencies

from fastapi import FastAPI
from pydantic import BaseModel, Field

# from pathlib import Path

import joblib
import pandas as pd

# Locate and load the trained pipeline
model = joblib.load("./models/titanic_pipeline.pkl")


# Create a FASTAPI app instance

app = FastAPI(
    title="Titanic Survival Prediction API",
    description="An API that predicts the survival of passengers on the Titanic based on their features.",
    version="1.0.0",
)

# Define the expected passenger information using Pydantic's BaseModel


class Passenger(BaseModel):
    Pclass: int = Field(ge=1, le=3)
    Sex: str
    Age: float | None = Field(default=None, ge=0, le=100)
    SibSp: int =  Field(ge=0)
    Parch: int = Field(ge=0)
    Fare: float = Field(ge=0)
    Cabin: str | None  = None
    Embarked: str | None = None


# Create an API endpoint for the homepage for health check

@app.get("/")
def home():
    return {
        "message": "Titanic Survival Prediction API is running!"
    }

# Create an API endpoint for predicting survival based on passenger information

@app.post("/predict")
def predict_survival(passenger: Passenger):

    # Convert the incoming passenger data to a DataFrame
    passenger_data = pd.DataFrame([passenger.model_dump()])

    # Make a prediction using the trained pipeline
    prediction = int(model.predict(passenger_data)[0])

    # Convert prediction into a readable format
    result = "Survived" if prediction == 1 else "Did not survive"

    # Return the prediction result
    return {
        "prediction": prediction,
        "result": result
    }