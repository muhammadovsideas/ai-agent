"""Oddiy matematik AI agent:
- modelga savol beradi
- kerak bo'lsa tool (funksiya) chaqirtiradi
- yakuniy javobni chiqaradi.
"""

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

# Agentga beriladigan toollar ro'yxati.
tools = [multiply]

# Prompt:
# - system: agentning qoidalari
# - human: foydalanuvchi kiritadigan savol
# - agent_scratchpad: agentning oraliq step-loglari
prompt = ChatPromptTemplate.from_messages([
    ("system", 'Siz yordamchi ekansiz. ReAct sifatida firk yuriting va faqat kerk bo\'lgan vositalardan foydalaning.'),
    ("human", "{input}"),
    MessagesPlaceholder("agent_scratchpad")
])

# Agent qurish va uni bajaruvchi bilan o'rash.
agent_runnable = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt)
agent = AgentExecutor(agent=agent_runnable, tools=tools)

if __name__ == "__main__":
    # Test savol: agent kerak bo'lsa multiply toolini ishlatadi.
    out = agent.invoke({"input": "7 va 8 ni ko'paytirganda javobi nima bo'ladi?"})
    print(out['output'])
