
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch

# Load API key
env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(env_path)

# Initialize model
model = ChatGroq(model="openai/gpt-oss-20b")

parser = StrOutputParser()

# Positive prompt
positive_prompt = ChatPromptTemplate.from_template(
    "Reply to this movie review in a positive way: {review}"
)

# Negative prompt
negative_prompt = ChatPromptTemplate.from_template(
    "Reply to this movie review in a negative way: {review}"
)

# Create chains
positive_chain = positive_prompt | model | parser
negative_chain = negative_prompt | model | parser

# Conditional chain
conditional_chain = RunnableBranch(
    (
        lambda x: "good" in x["review"].lower()
        or "super" in x["review"].lower(),
        positive_chain
    ),
    negative_chain
)

# Input
result = conditional_chain.invoke({
    "review": "The movie was super. I enjoyed the moment."
})

print(result)
