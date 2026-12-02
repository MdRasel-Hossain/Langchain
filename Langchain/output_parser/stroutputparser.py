from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pathlib import Path
from dotenv import load_dotenv

# Load API key
env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(env_path)

model = ChatGroq(model = "openai/gpt-oss-20b")

prompt = PromptTemplate.from_template(
    "Explain {topic} in simple English within 5 sentences."
)

parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke( { 
    "topic" : "Machine Learning V Data Science"
 }  )


print("Result:", result)
print("Type:", type(result))