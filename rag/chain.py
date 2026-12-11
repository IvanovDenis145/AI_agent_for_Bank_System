import os
from dotenv import load_dotenv
from langchain_gigachat.chat_models import GigaChat
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.embeddings import HuggingFaceEmbeddings
from config.prompts import RAG_SYSTEM_PROMPT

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

prompt = ChatPromptTemplate.from_messages([
    ("system", RAG_SYSTEM_PROMPT),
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