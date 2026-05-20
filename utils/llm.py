import os
from langchain_groq import ChatGroq
from dotenv import load_dotenv

# Load environment variables from the local .env file
load_dotenv()

def get_llm(temperature: float = 0):
    # Ensure the API key is being grabbed from the environment
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Missing GROQ_API_KEY in environment variables.")
        
    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=temperature,
        api_key=api_key,
        max_retries=2,
    )