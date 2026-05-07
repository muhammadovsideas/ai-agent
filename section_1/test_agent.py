"""Eng sodda test:
modelga bitta savol yuborib javobini ko'rish.
"""

# ChatGroq: Groq API orqali chat modelni chaqirish uchun.
from langchain_groq import ChatGroq

# load_dotenv: .env ichidagi API key ni kodga olib kiradi.
from dotenv import load_dotenv
import os

# .env dagi o'zgaruvchilarni (masalan GROQ_API_KEY) yuklaymiz.
load_dotenv()

# LLM obyektini yaratamiz: model nomi, ijodkorlik darajasi (temperature), API key.
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.4,
    groq_api_key=os.getenv("GROQ_API_KEY")
)

# invoke: modelga matn yuborib javob oladi.
response = llm.invoke("Ai agent nma?,o'zbekchada javob ber")
print(response)
