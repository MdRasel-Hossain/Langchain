
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# Load environment variables
env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(env_path)

# Initialize model
model = ChatGroq(model="openai/gpt-oss-20b")

# Chat history
chat_history = [
    SystemMessage(
        content="You are a helpful assistant. Always answer in 1-2 sentences."
    )
]

# Chatbot
while True:
    user_input = input("You : ")

    if user_input.lower().strip() == "exit":
        break

    chat_history.append(HumanMessage(content=user_input))

    result = model.invoke(chat_history)

    chat_history.append(AIMessage(content=result.content))

    print("AI :", result.content)

print("Printing chat history:", chat_history)
