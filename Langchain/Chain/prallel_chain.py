from dotenv import load_dotenv
from langchain_groq import ChatGroq 
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel


from pathlib import Path
from dotenv import load_dotenv

# Load API key
env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(env_path)

model = ChatGroq(model= "openai/gpt-oss-20b")

parser = StrOutputParser()


prompt1 = PromptTemplate(
    template = "Summarize the following text in 3 short lines: \n {text}",
    input_variables=["text"]
) 
prompt2 = PromptTemplate(
    template = "Write 3 simple quesions from the following text : \n {text}",
    input_variables=["text"]
) 


parallel_chain = RunnableParallel(
    {
        "Summary" : prompt1 | model | parser, 
        "questions": prompt2 | model | parser
    }
)

text = """
A neural network is a machine learning model inspired by the structure of the human brain. It consists of interconnected artificial neurons that process information, learn patterns from data, and make predictions or decisions. Neural networks are widely used in image recognition, speech recognition, natural language processing, and artificial intelligence.

"""
result = parallel_chain.invoke({"text":text})


print("summary:\n", result["Summary"])
print("\nquestions:\n", result["questions"])



parallel_chain.get_graph().print_ascii()

