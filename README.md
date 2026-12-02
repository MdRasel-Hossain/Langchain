## LangChain & Generative AI Projects
A collection of hands-on projects exploring Generative AI and Large Language Model (LLM) application development using Python and LangChain.

This repository demonstrates practical implementations of LLM integration, prompt engineering, structured output generation, output parsing, conversational AI with chat history, and sequential, parallel, and conditional chains.

The projects focus on understanding core LangChain concepts and building a foundation for developing intelligent, scalable AI applications.
# LangChain & Generative AI Projects

I have built  how to develop applications with large language models (LLMs) and LangChain.

I started with basic model calls and gradually moved on to prompt templates, structured outputs, chat history, and multi-step chains. This repository brings those exercises together in one place. My goal is to understand not just how to call an LLM, but how to connect its responses to useful application workflows.

## What I've worked on

| Area | What I explored |
| --- | --- |
| **LLM integration** | Calling language models through LangChain, including Groq-based examples and experiments with other providers. |
| **Prompt engineering** | Reusable prompt templates, dynamic inputs, and response formatting. |
| **Chatbots** | Terminal-based and Streamlit chat interfaces, including session-based conversation history. |
| **Structured output** | Defining response schemas with `TypedDict` and Pydantic. |
| **Output parsing** | Working with string, JSON, structured, and Pydantic-based output parsers. |
| **LangChain chains** | Building sequential, parallel, and conditional workflows with LangChain runnables. |

## Project structure

```text
Phitron/
│
├── Langchain/
│   │
│   ├── chat_model/
│   │   ├── chatgroq.py
│   │   ├── gemini_demo.py
│   │   ├── hugging_face_demo.py
│   │   └── streamlit_demo.py
│   │
│   ├── Message/
│   │   ├── simple_chatbot.py
│   │   ├── chatbot_with_ui.py
│   │   └── final_chatbot.py
│   │
│   ├── prompts/
│   │   ├── static_ui.py
│   │   ├── dynamic_ui.py
│   │   ├── modern_version.py
│   │   └── template.json
│   │
│   ├── Structured_Output/
│   │   ├── typeddict_demo_2.py
│   │   ├── pydantic_demo.py
│   │   └── pydantic_demo_2.py
│   │
│   ├── output_parser/
│   │   ├── stroutputparser.py
│   │   ├── jsonoutputparser.py
│   │   ├── structured_output_parser.py
│   │   └── Pydantic_output_parser.py
│   │
│   ├── Chain/
│   │   ├── without_chain.py
│   │   ├── Sequential_chain.py
│   │   ├── prallel_chain.py
│   │   ├── parallel_chain_2.py
│   │   ├── conditional_chain.py
│   │   ├── conditional_chain_2.py
│   │   └── test.py
│   │
│   ├── llm_model.py
│   └── LLM_Course
│
├── lambda_function.ipynb
├── requirements.txt
├── template.json
├── .gitignore
└── README.md
```

## Examples

**Chatbots with conversation history**  
I built simple chatbots to explore the difference between sending a single user message and passing the conversation history back to an LLM. I also used Streamlit to create a basic chat interface.

**Structured data from LLM responses**  
I experimented with `TypedDict`, Pydantic, and LangChain output parsers to extract specific fields instead of relying on free-form text. One exercise uses a resume as input to produce structured candidate information.

**Multi-step LLM workflows**  
I worked with sequential chains to pass the result of one step into another, parallel chains to run independent tasks on the same input, and conditional chains to choose a response path based on a review's sentiment.

## Tools and technologies

- **Language:** Python
- **LLM framework:** LangChain
- **Model integrations:** Groq, with examples exploring Google Gemini and Hugging Face
- **Interfaces:** Streamlit
- **Data schemas and validation:** Pydantic, `TypedDict`
- **Development:** VS Code, Jupyter Notebook, Git, GitHub



## What I'm learning next

I'm continuing to explore ways to make LLM applications more useful and reliable, including better prompting, error handling, retrieval-augmented generation (RAG), and evaluation.

