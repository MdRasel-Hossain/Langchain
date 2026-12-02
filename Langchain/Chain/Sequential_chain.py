from dotenv import load_dotenv
from langchain_groq import ChatGroq 
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pathlib import Path

# Load API key
env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(env_path)


prompt1 = PromptTemplate(
    template = """
    Evaluate the following Student's Answer. 
    Question : {question}
    Student's Answer : {answer}

    Provide a detailed evaluation inlcuding: 
    -correctness 
    -strengths 
    -weaknesses
    -suggestions for improvement

         """, 
    input_variables=["question","answer"]
)

prompt2 = PromptTemplate(
    template = """
    Convert the following detailed evaluation into a concise 5-point feedback:
    {evaluation}

         """, 
    input_variables=["evaluation"]
)


model = ChatGroq(model= "openai/gpt-oss-20b")

parser = StrOutputParser()

#chain 
chain = prompt1 | model | parser | prompt2 | model | parser


result = chain.invoke({
    "question":"What is Computer Vision",
    "answer": """
   Computer Vision is a field of artificial intelligence that
    allows computers to understand and analyze images and videos.
    It uses machine learning and deep learning techniques to
    recognize objects, detect faces, and identify patterns in
    visual data. Computer Vision is widely used in self-driving
    cars, medical imaging, facial recognition, and security systems.
         """
    })


print(result)

chain.get_graph().print_ascii()