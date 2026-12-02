from langchain_groq import ChatGroq
from pydantic import BaseModel , EmailStr, Field
from typing import Optional 
from pathlib import Path
from dotenv import load_dotenv

env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(env_path)
class JobApplication(BaseModel): 
    name : str = "Unknown"

    experience : Optional[int] = None

    email : EmailStr

    expected_salary : int = Field( gt =0  , description="Expected Annual Salary of the candidate" )


#create the model 

model = ChatGroq(model= "openai/gpt-oss-20b")

#create a structured model 

structured_model = model.with_structured_output(JobApplication)


#invoke the model 

result = structured_model.invoke(
    """My name is Rasel Hossain. I have 2 years of experience
    as a Machine Learning and Deep Learning Enginner.

    My email is rasel12345@gmail.com.
    I am expecting an annual salary of 50000 Euros.
    """
)

print(result)