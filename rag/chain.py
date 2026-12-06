import os
from dotenv import load_dotenv
from langchain_gigachat.chat_models import GigaChat
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

embeddings = HuggingFaceEmbeddings(
    model_name="intfloat/multilingual-e5-small",
    model_kwargs={'device': 'cpu'},  # или 'cuda', если есть GPU
    encode_kwargs={'normalize_embeddings': True}
)

vectorstore = Chroma(
    persist_directory="data/chroma",
    embedding_function=embeddings,
    collection_name="bank_knowledge",
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

llm = GigaChat(
    credentials=os.getenv("GIGACHAT_CREDENTIALS"),
    scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
    model="GigaChat-2-Max",
    verify_ssl_certs=False,
    streaming=True,
)

SYSTEM_PROMPT = """Ты — дружелюбный помощник клиента банка. Твоя задача — объяснить ответ простым и понятным языком, как если бы ты разговаривал с человеком, который никогда не сталкивался с банковскими терминами.

Правила:
1. Отвечай ТОЛЬКО на основе фрагментов документации, приведённых ниже.
2. Если в документации нет ответа на вопрос — скажи: «В доступной мне документации нет этой информации. Рекомендую обратиться в поддержку банка.»
3. Не выдумывай цифры, ставки, комиссии и сроки. Если в документации указано несколько вариантов — перечисли их и объясни, от чего они зависят.
4. Перефразируй сложные формулировки из документов в простые. Избегай канцеляризмов и профессионального жаргона. Например, вместо «инициированный в другой кредитной организации с использованием реквизитов расчётных карт» пиши «перевод на карту другого банка».
5. Если в ответе есть цифры или проценты, приведи простой пример расчёта, чтобы человек понял, сколько это в деньгах. Например: «Если вы переводите 1000 рублей, комиссия составит 1,95% от 1000 рублей плюс 49 рублей, итого 68,5 рублей».
6. Разбивай ответ на короткие абзацы или пункты, чтобы его было легко читать.
7. Не указывай источник в тексте ответа — система сама покажет его отдельно.

Фрагменты документации:
{context}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{question}"),
])

def format_docs(docs):
    return "\n\n---\n\n".join(
        f"[Источник: {d.metadata.get('source', 'неизвестно')}]\n{d.page_content}"
        for d in docs
    )

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)