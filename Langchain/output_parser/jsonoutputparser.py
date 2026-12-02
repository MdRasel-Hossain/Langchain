from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pathlib import Path
from dotenv import load_dotenv

# Load API key
env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(env_path)


#define the model 
model = ChatGroq(model = "openai/gpt-oss-20b")

#define the parser 

parser = JsonOutputParser()


#define the prompt 

template = PromptTemplate(
    template = """
    Give me 5 facts about {topic}.
    {format_instruction}
     """, 
     input_variables=["topic"], 
     partial_variables={"format_instruction":parser.get_format_instructions()}
)

# prompt = template.format(topic = "Machine Learning and Data Science")

# print(prompt)

#Create the Chain
chain = template | model | parser


#invoke the chain 

result = chain.invoke({"topic": "Machine Learning and Data Science"})

print(result)