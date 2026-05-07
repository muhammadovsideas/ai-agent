"""Tarjima qiluvchi oddiy zanjir (chain) namunasi."""

# PromptTemplate: promptda o'zgaruvchili andoza yaratadi (masalan {english}).
from langchain_core.prompts import PromptTemplate

# LLMChain: prompt + model ni bitta oqimga birlashtiradi.
from langchain_classic.chains import LLMChain

# ChatGroq: Groq modelini ishlatish uchun.
from langchain_groq.chat_models import ChatGroq

# .env dan API key yuklash uchun.
from dotenv import load_dotenv
import os

# .env o'zgaruvchilarini yuklaymiz.
load_dotenv()

# LLM sozlamasi.
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.4,
    groq_api_key=os.getenv("GROQ_API_KEY")
)   

# Tarjima uchun prompt andoza: {english} joyiga kiruvchi matn qo'yiladi.
template = "Matinni o'zbek tiliga tarjima qiling: \n{english}"

# Prompt obyektini yasash.
prompt = PromptTemplate(input_variables=["english"], template=template)

# Chain: "prompt -> model -> javob" ketma-ketligi.
chain  = LLMChain(llm=llm, prompt=prompt)

# run: chain ga oddiy matn berib natija olish.
output = chain.run("Hello, My name is Muzaffar, I am a software engineer.")

print(output)
