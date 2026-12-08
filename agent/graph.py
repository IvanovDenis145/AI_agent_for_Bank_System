import os
import uuid
import sqlite3
from typing import Annotated, TypedDict, Literal, Optional

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_gigachat.chat_models import GigaChat
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver

from rag.chain import retriever, format_docs

load_dotenv()

# ---------- 1. Состояние графа ----------
class AgentState(TypedDict):
    messages: Annotated[list, lambda x, y: x + y]
    question: str
    intent: Optional[str]         # "consultation" или "operation"
    operation_name: Optional[str] # "balance", "block", "history"
    context: Optional[str]
    tool_result: Optional[dict]


# ---------- 2. Инициализация ----------
llm = GigaChat(
    credentials=os.getenv("GIGACHAT_CREDENTIALS"),
    scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
    model="GigaChat-2-Max",
    verify_ssl_certs=False,
    streaming=True,
)

_checkpoint_conn = sqlite3.connect("data/langgraph_checkpoints.db", check_same_thread=False)
checkpointer = SqliteSaver(_checkpoint_conn)


# ---------- 3. Узлы графа ----------
def intent_router(state: AgentState) -> dict:
    # Если UI-меню передало explicit intent="operation", сразу идем в операции
    if state.get("intent") == "operation":
        return {"intent": "operation"}
    
    question = state["question"].lower()
    
    # Проверяем, не пытается ли пользователь сделать операцию текстом
    operation_keywords = ["покажи баланс", "мой баланс", "заблокируй", "переведи", "отправь", "история операций"]
    if any(kw in question for kw in operation_keywords):
        return {"intent": "reject_operation"}
        
    # Во всех остальных случаях — это консультация (RAG)
    return {"intent": "consultation"}


def route_by_intent(state: AgentState) -> str:
    intent = state.get("intent")
    if intent == "operation":
        return "tool_call"
    elif intent == "reject_operation":
        return "reject_operation"
    else:
        return "retrieve"


def reject_operation(state: AgentState) -> dict:
    """Ответ для тех, кто пытается делать операции через чат."""
    response_text = "Для выполнения операций (проверка баланса, блокировка карты и т.д.) используйте, пожалуйста, специальное меню действий в левой боковой панели."
    return {"messages": [AIMessage(content=response_text)]}


def retrieve(state: AgentState) -> dict:
    docs = retriever.invoke(state["question"])
    if not docs:
        return {"context": ""}
    return {"context": format_docs(docs)}


def tool_call(state: AgentState) -> dict:
    """Имитация вызова банковских API на основе выбранной кнопки."""
    op = state.get("operation_name")
    
    if op == "balance":
        result = {"balance": 15000.50, "currency": "RUB"}
    elif op == "block":
        result = {"status": "success", "message": "Ваша карта успешно заблокирована."}
    elif op == "history":
        result = {
            "transactions": [
                {"date": "2026-12-01", "amount": -1500, "description": "Оплата в магазине"},
                {"date": "2026-11-30", "amount": 5000, "description": "Зачисление зарплаты"},
            ]
        }
    else:
        result = {"error": "Неизвестная операция"}
    
    return {"tool_result": result}


def generate_response(state: AgentState) -> dict:
    context = state.get("context", "")
    tool_result = state.get("tool_result", None)
    history = state.get("messages", [])
    
    # Если инструмент вернул ошибку
    if tool_result and "error" in tool_result:
        response_text = "Извините, не удалось выполнить операцию. Обратитесь в службу поддержки."
        return {"messages": [AIMessage(content=response_text)]}

    if tool_result and "error" not in tool_result:
        # Ветка успешной операции
        system = f"""Ты — помощник клиента банка. Ответь на запрос пользователя, используя результат вызова инструмента.
Результат операции: {tool_result}
Правила:
1. Объясни результат простым и понятным языком.
2. Не выдумывай цифры, которых нет в результате."""
    else:
        # Ветка консультации (RAG)
        if not context or context.strip() == "":
            system = "Ты — помощник банка. В документации нет ответа. Вежливо сообщи об этом и предложи обратиться в поддержку."
        else:
            system = f"""Ты — помощник клиента банка. Отвечай на русском языке, вежливо и по делу.
Правила:
1. Отвечай ТОЛЬКО на основе фрагментов документации, приведённых ниже.
2. Не выдумывай цифры, ставки, комиссии и сроки.
3. Перефразируй сложные формулировки в простые.

Фрагменты документации:
{context}
"""
    
    messages_for_llm = [SystemMessage(content=system)]
    for msg in history[-6:]:
        if isinstance(msg, (HumanMessage, AIMessage)):
            messages_for_llm.append(msg)
    
    response = llm.invoke(messages_for_llm)
    return {"messages": [AIMessage(content=response.content)]}


# ---------- 4. Сборка графа ----------
def build_graph():
    builder = StateGraph(AgentState)
    
    builder.add_node("intent_router", intent_router)
    builder.add_node("retrieve", retrieve)
    builder.add_node("tool_call", tool_call)
    builder.add_node("reject_operation", reject_operation)
    builder.add_node("generate_response", generate_response)
    
    builder.add_edge(START, "intent_router")
    
    builder.add_conditional_edges(
        "intent_router",
        route_by_intent,
        {
            "retrieve": "retrieve",
            "tool_call": "tool_call",
            "reject_operation": "reject_operation"
        }
    )
    
    builder.add_edge("retrieve", "generate_response")
    builder.add_edge("tool_call", "generate_response")
    builder.add_edge("reject_operation", END) # После отказа сразу выходим
    builder.add_edge("generate_response", END)
    
    return builder.compile(checkpointer=checkpointer)

app_graph = build_graph()