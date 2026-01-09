from typing import Annotated , Literal , Optional
from fastapi import FastAPI , Path , HTTPException , Query
from fastapi.responses import JSONResponse
import json , pickle 
import pandas as pd 
from pydantic import BaseModel , Field , computed_field

with open('review_analyzer.pkl' , 'rb') as f :
    model = pickle.load(f) 

app = FastAPI() 
class UserInput(BaseModel):
    # EstimatedSalary : Annotated[int , Field(... , gt=0 , description="Salary of user")]
    # Age : Annotated[int , Field(... , gt=0 , description="Age of user")]
    interest : Annotated[ str, Field(... , description="write your interest")]
    

@app.post('/predict')
def predict(data: UserInput):
    inputdf = pd.DataFrame([{
        'interest': data.interest
    }])
    
    prediction = model.predict(inputdf)[0]
    
    return JSONResponse(
        status_code=200,
        content={'Buy premium': int(prediction)}
    )