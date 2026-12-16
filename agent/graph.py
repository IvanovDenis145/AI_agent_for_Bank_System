import os
import uuid
import sqlite3
from typing import Annotated, TypedDict, Literal, Optional
from venv import logger

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_gigachat.chat_models import GigaChat
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from config.prompts import RAG_SYSTEM_PROMPT, OPERATION_SYSTEM_PROMPT

from tools import MockBankingAPI

from rag.chain import retriever, format_docs

load_dotenv()

# ---------- 1. Состояние графа ----------
class AgentState(TypedDict):
    messages: Annotated[list, lambda x, y: x + y]
    question: str
    intent: Optional[str]         # "consultation" или "operation"
    operation_name: Optional[str] # "balance", "block", "history"
    tool_name: Optional[str]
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

banking_api = MockBankingAPI()

_checkpoint_conn = sqlite3.connect("data/langgraph_checkpoints.db", check_same_thread=False)
checkpointer = SqliteSaver(_checkpoint_conn)


# ---------- 3. Узлы графа ----------
def intent_router(state: AgentState) -> dict:
    # Если UI-меню передало explicit intent="operation", сразу идем в операции
    # И ОБЯЗАТЕЛЬНО очищаем старые данные из памяти!
    if state.get("intent") == "operation":
        return {
            "intent": "operation", 
            "tool_result": None, 
            "tool_name": None, 
            "context": None
        }
    
    question = state["question"].lower()
    
    # Проверяем, не пытается ли пользователь сделать операцию текстом
    operation_keywords = ["покажи баланс", "мой баланс", "заблокируй", "переведи", "отправь", "история операций"]
    if any(kw in question for kw in operation_keywords):
        return {
            "intent": "reject_operation",
            "tool_result": None, 
            "tool_name": None, 
            "context": None
        }
        
    # Во всех остальных случаях — это консультация (RAG). Очищаем старые операции!
    return {
        "intent": "consultation",
        "tool_result": None, 
        "tool_name": None, 
        "context": None
    }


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
    """Вызов банковского API на основе выбранной кнопки."""
    op = state.get("operation_name")
    
    try:
        if op == "balance":
            # Делаем запрос к API
            api_response = banking_api.get_balance(account_id="40817810099910004312")
            result = api_response.get("data", api_response)
            
        elif op == "block":
            api_response = banking_api.block_card(card_id="4276123456789012")
            result = api_response # Для блокировки возвращаем весь ответ (там есть message)
            
        elif op == "history":
            api_response = banking_api.get_transaction_history(account_id="40817810099910004312")
            result = api_response.get("data", api_response)
            
        else:
            result = {"error": "Неизвестная операция"}
            
    except Exception as e:
        # Обработка непредвиденных ошибок (например, таймаут сети)
        logger.error(f"Ошибка при вызове Banking API: {e}")
        result = {"error": "Сервис временно недоступен. Попробуйте позже."}
    
    # Возвращаем результат и имя операции для логирования
    return {"tool_result": result, "tool_name": op}


def generate_response(state: AgentState) -> dict:
    context = state.get("context", "")
    tool_result = state.get("tool_result", None)
    intent = state.get("intent") # <-- Смотрим на текущее намерение
    history = state.get("messages", [])
    
    # ВЕТКА 1: ОПЕРАЦИИ
    if intent == "operation":
        # ...
        system = OPERATION_SYSTEM_PROMPT.format(tool_result=tool_result)

    # ВЕТКА 2: КОНСУЛЬТАЦИИ (RAG)
    else:
        # ...
        system = RAG_SYSTEM_PROMPT.format(context=context)
    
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