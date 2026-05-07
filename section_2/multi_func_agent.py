"""
Oddiy matematik AI agent:
- modelga savol beradi
- kerak bo'lsa tool (funksiya) chaqirtiradi
- yakuniy javobni chiqaradi.
"""
from typing import Dict
# ChatPromptTemplate: modelga yuboriladigan xabarlar andozasi.
# MessagesPlaceholder: agentning oraliq fikr/tool natijalarini promptga joylaydi.
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# create_tool_calling_agent: model + tool + prompt dan "agent mantiqi" yasaydi.
# AgentExecutor: agentni real ishlatadigan bajaruvchi (invoke shu yerda).
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent

# ChatGroq: Groq API orqali chat model bilan ishlash uchun wrapper.
from langchain_groq.chat_models import ChatGroq

# @tool dekoratori oddiy funksiyani agent ishlata oladigan "tool"ga aylantiradi.
from langchain_core.tools import tool

# Internetdan malumot qidirish uchun model, LangSearch model kuchliroq.
from langchain_community.tools import DuckDuckGoSearchRun

# model xotirasi uchun oddiy in-memory chat history yasaydi va run ulaydi.
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables import RunnableWithMessageHistory

# .env fayldagi maxfiy sozlamalarni (masalan API key) yuklaydi.
from dotenv import load_dotenv
import os

# .env dan GROQ_API_KEY ni olish uchun.
load_dotenv()

# LLM sozlamasi: qaysi model va qanday temperaturada ishlashini belgilaymiz.
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    groq_api_key=os.getenv("GROQ_API_KEY")
)   

@tool
def multiply(a: int, b: int) -> int:
    """Ikki sonni ko'paytiradi.

    Agent hisob-kitobni o'zi taxmin qilmasdan, shu toolni chaqirishi mumkin.
    """
    return a * b


search_tool = DuckDuckGoSearchRun()  # Internetdan malumot qidirish uchun tool.
tools = [search_tool,multiply]   
 

# Prompt:
# - system: agentning qoidalari
# - human: foydalanuvchi kiritadigan savol
# - agent_scratchpad: agentning oraliq step-loglari
prompt = ChatPromptTemplate.from_messages([
    ("system", 'Siz yordamchi ekansiz. ReAct sifatida firk yuriting va faqat kerk bo\'lgan vositalardan foydalaning.'),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder("agent_scratchpad")
])

# Agent qurish va uni bajaruvchi bilan o'rash.
agent_runnable = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt)
agent = AgentExecutor(agent=agent_runnable, tools=tools)

_store: Dict[str, InMemoryChatMessageHistory] = {}

def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    """Har bir session uchun alohida chat history saqlaydi."""
    if session_id not in _store:
        _store[session_id] = InMemoryChatMessageHistory()
    return _store[session_id]

agent_with_memory = RunnableWithMessageHistory(
    agent,
    get_session_history,
    history_messages_key="chat_history"
)

def ask(session_id: str, question: str) -> str:
    """Agentga savol berish uchun oddiy funksiya."""
    cfg = {"configurable": {"session_id": session_id}}
    result = agent_with_memory.invoke({"input": question}, config=cfg)
    return result.get('output', str(result))

if __name__ == "__main__":
    session_id = 'muzaffar_session'
    print(ask(session_id,"Salom, mening ismim Muzaffar"))
    print(ask(session_id,"O'zbekitondagi eng katta shahar qaysi va qancha maydoni bor"))
    print(ask(session_id,"Mening ismim nima?"))
    
