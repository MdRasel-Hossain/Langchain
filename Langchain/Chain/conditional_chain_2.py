
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch, RunnableLambda

# Load API key
env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(env_path)

# Model
model = ChatGroq(model="openai/gpt-oss-20b")
parser = StrOutputParser()

# Step 1: Classify review
classifier_prompt = ChatPromptTemplate.from_template(
    """Classify this movie review as positive or negative.
Return only one word: positive or negative.

Review: {review}"""
)

classifier_chain = classifier_prompt | model | parser

# Step 2: Create response chains
positive_prompt = ChatPromptTemplate.from_template(
    "Write a friendly positive reply to this review: {review}"
)

negative_prompt = ChatPromptTemplate.from_template(
    "Write a polite, understanding reply to this negative review: {review}"
)

positive_chain = positive_prompt | model | parser
negative_chain = negative_prompt | model | parser

# Step 3: Choose the branch
branch = RunnableBranch(
    (lambda x: x["sentiment"] == "positive", positive_chain),
    negative_chain
)

# Step 4: Add sentiment while keeping original review
def classify_review(data):
    sentiment = classifier_chain.invoke(data).strip().lower()
    return {
        "review": data["review"],
        "sentiment": sentiment
    }

conditional_chain = RunnableLambda(classify_review) | branch

# Step 5: Run
result = conditional_chain.invoke({
    "review": "The movie was super. I enjoyed the moment."
})

print(result)
