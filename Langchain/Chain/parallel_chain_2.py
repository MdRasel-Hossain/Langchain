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

model1 = ChatGroq(model= "openai/gpt-oss-20b")
model2 = ChatGroq(model= "openai/gpt-oss-20b")




prompt1 = PromptTemplate(
    template = "Gnerate short and simple notes from the following text \n {text}",
    input_variables=["text"]
) 
prompt2 = PromptTemplate(
    template = "Generate 5 short question from the following text \n {text}",
    input_variables=["text"]
) 

prompt3 = PromptTemplate(
    template = "Merge the provided notes and quiz into a single document \n notes -> {notes} and quiz -> {quiz}",
    input_variables=["notes","quiz"]
) 

parser = StrOutputParser()


parallel_chain = RunnableParallel(
    {
        "notes" : prompt1 | model1 | parser, 
        "quiz": prompt2 | model2 | parser
    }
)


merge_chain = prompt3 | model1 | parser #workflow 

chain = parallel_chain | merge_chain

text = """
A neural network is a machine learning model inspired by the structure of the human brain. It consists of interconnected artificial neurons that process information, learn patterns from data, and make predictions or decisions. Neural networks are widely used in image recognition, speech recognition, natural language processing, and artificial intelligence.
"""


result = chain.invoke({"text":text})


print(result)






chain.get_graph().print_ascii()

