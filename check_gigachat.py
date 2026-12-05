import os
from dotenv import load_dotenv
from langchain_gigachat.chat_models import GigaChat

load_dotenv()
print("CREDENTIALS найден:", bool(os.getenv("GIGACHAT_CREDENTIALS")))
print("Длина ключа:", len(os.getenv("GIGACHAT_CREDENTIALS", "")))

llm = GigaChat(
    credentials=os.getenv("GIGACHAT_CREDENTIALS"),
    scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
    model="GigaChat-2-Max",          # для качества ответов; Lite быстрее и дешевле
    verify_ssl_certs=False,       # только для разработки!
    streaming=True,
)

response = llm.invoke("Кратко объясни, что такое эквайринг, для клиента банка.")
print(response.content)

