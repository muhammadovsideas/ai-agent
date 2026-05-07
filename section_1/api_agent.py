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
from ddgs import DDGS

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
def web_search(query: str) -> str:
    """Internetdan ma'lumot qidiradi va topilgan qisqa natijalarni qaytaradi."""

    def _run_ddgs(search_query: str) -> str:
        with DDGS() as ddgs:
            results = list(ddgs.text(search_query, max_results=5, backend="html"))
        if not results:
            return "Qidiruvda natija topilmadi."
        lines = []
        for idx, item in enumerate(results, start=1):
            title = item.get("title", "")
            href = item.get("href", "")
            body = item.get("body", "")
            lines.append(f"{idx}. {title}\n{href}\n{body}")
        return "\n\n".join(lines)

    try:
        return _run_ddgs(query)
    except Exception as first_err:
        # O'zbekcha matnda apostrof/qo'shtirnoq bo'lganda ba'zi endpointlar yiqilishi mumkin.
        normalized = query.replace("'", " ").replace("`", " ")
        if normalized != query:
            try:
                return _run_ddgs(normalized)
            except Exception as second_err:
                return f"Qidiruv xatosi: {second_err}"
        return f"Qidiruv xatosi: {first_err}"

tools = [web_search]
 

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
    out = agent.invoke({"input": "O'zbekitondagi eng katta shahar qaysi va qancha maydoni bor, 2026-yil 24-aprel kuni ob havo malumotlari, qaysi manbalardan oldingiz ularni ham ayting?"})
    print(out['output'])
