from langchain_groq import ChatGroq 
from pathlib import Path
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Literal, Optional
env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(env_path)


model = ChatGroq(model= "openai/gpt-oss-20b")

#define the schema 

class ResumeAnalysis(TypedDict):

    key_skills : Annotated[  list[str], "Extract all important technical and soft skills from the resume" ]

    summary : Annotated[str, "write a brief summary of the Candidate's profile"]

    experience_level : Annotated[ Literal["entry_level","mid-level","senior-level"], "Classify the Candidate's Experience level" ]

    strengths : Annotated[ Optional[list[str]], "List the candidate's major strengths" ]

    weaknesses : Annotated[ Optional[list[str]], "List the candidate's possible weaknesses or ares for improvement" ]


    candidate_name : Annotated[ str, "Extract the name of the Candidate from the resume" ]



#create structured output 

structured_model = model.with_structured_output(ResumeAnalysis)

result = structured_model.invoke(
    """ Md Rasel Hossain
Machine Learning & AI Developer | Python | Data Science
Brückenstr. 52, 47053 Duisburg, Germany | rasel82@gmail.com | +49 157 3000

PROFILE  SUMMARY
I am a Master's student in AI and Data Science at Heinrich Heine University Düsseldorf and have practical experience in building and implementing machine learning models. I have experience creating ML pipelines in Python, from data preprocessing and feature engineering to model training, hyperparameter optimization, and production deployment. I am looking for an internship or a working student position in the field of AI/ML to apply my skills to solving real-world problems and to collaborate in a team.
EDUCATION
M.Sc. in Artificial Intelligence and Data Science
Heinrich Heine University Düsseldorf, Germany | Oct 2022 – Present (Expected: 2027)
Core modules: Machine Learning, Deep Learning, Statistical Learning, Computer Vision, Representation Learning
 B.Sc. in Mathematics
Govt. Titumir College, Dhaka, Bangladesh | 2020
Core modules: Linear Algebra, Numerical Analysis, Calculus, Fundamental of Mathematical modeling

TECHNICAL SKILLS
ML Libraries & Frameworks: Python, Scikit-learn, PyTorch, NumPy, Pandas, Matplotlib, Seaborn, Plotly
Model Development: Supervised learning, Unsupervised Learning, Regression, classification, hyperparameter tuning, cross-validation
Deployment & Tools: Gradio, Hugging Face, Git, Visual Studio Code, Anaconda, Jupyter notebook

PROJECTS
Global Movie Box Office Revenue Prediction GitHub | Huggingface.co / Google Colab
I cleaned and preprocessed a Kaggle movie dataset on films. I performed exploratory data analysis and feature selection to identify key revenue predictors.
Developed a linear regression model and used cross-validation hyperparameter tuning to make it more accurate and reliable
Created interactive visualizations with Plotly to communicate model insights and revenue trends.
Deployed a live demo on Hugging Face Spaces using a Gradio web interface and end-to-end model access.
communication within diverse teams.
CERTIFICATIONS & COURSES
AI/ML Bootcamp – Phitron | Oct 2025 – Present
Covering Advanced Python, Machine Learning, Deep Learning, model deployment and real-world project development.
LANGUAGES
Bangla (Native) | English (Fluent (C1)) | German (Basic (A2))    """
)

# print(result)
# print(result['candidate_name'])

# print(type(result))
from pprint import pprint

pprint(result, sort_dicts=False)

#print(result)