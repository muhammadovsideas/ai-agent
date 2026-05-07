"""LangChain uslubida message obyekt bilan modelni test qilish."""

# ChatGroq: Groq modelini LangChain ichida ishlatish uchun.
from langchain_groq import ChatGroq

# HumanMessage: "foydalanuvchi xabari" formatidagi obyekt.
# Ko'p-xabarli chat oqimida foydali.
from langchain_core.messages import HumanMessage

# .env fayldan API key yuklash uchun.
from dotenv import load_dotenv
import os
 
# .env o'zgaruvchilarini yuklaymiz.
load_dotenv()

# Model konfiguratsiyasi.
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.1,
    groq_api_key=os.getenv("GROQ_API_KEY")

)
# Modelga HumanMessage ko'rinishida so'rov yuboramiz.
response = llm.invoke([HumanMessage(content="Salom, LLM model nma?")])
print(response)
 
