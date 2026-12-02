from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(env_path, override=True)

model = ChatGoogleGenerativeAI(
    model="gemini-flash-latest"
)

result = model.invoke("What is the capital of Netherlands?")
print(result.content)