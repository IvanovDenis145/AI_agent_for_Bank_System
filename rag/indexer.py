import os
import pdfplumber
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

def table_to_markdown(table):
    """Преобразует таблицу (список списков) в Markdown-строку."""
    if not table or not table[0]:
        return ""
    # Первая строка — заголовок
    headers = [str(cell) if cell is not None else "" for cell in table[0]]
    markdown = "| " + " | ".join(headers) + " |\n"
    markdown += "| " + " | ".join(["---"] * len(headers)) + " |\n"
    # Остальные строки — данные
    for row in table[1:]:
        cells = [str(cell) if cell is not None else "" for cell in row]
        markdown += "| " + " | ".join(cells) + " |\n"
    return markdown

def build_vectorstore(docs_dir: str = "data/knowledge_base", persist_dir: str = "data/chroma"):
    documents = []

    for filename in os.listdir(docs_dir):
        if not filename.lower().endswith(".pdf"):
            continue
        path = os.path.join(docs_dir, filename)

        with pdfplumber.open(path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                # 1. Извлекаем обычный текст
                text = page.extract_text() or ""
                if text.strip():
                    documents.append(Document(
                        page_content=text,
                        metadata={"source": filename, "page": page_num, "type": "text"}
                    ))

                # 2. Извлекаем таблицы и конвертируем в Markdown
                tables = page.extract_tables()
                for table_idx, table in enumerate(tables):
                    md_table = table_to_markdown(table)
                    if md_table.strip():
                        documents.append(Document(
                            page_content=f"Таблица {table_idx + 1}:\n{md_table}",
                            metadata={
                                "source": filename,
                                "page": page_num,
                                "type": "table"
                            }
                        ))

    # Чанкинг: для таблиц можно использовать меньший размер, чтобы не разрывать структуру
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " "],
    )
    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="intfloat/multilingual-e5-small",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )

    vectorstore = Chroma(
        collection_name="bank_knowledge",
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )

    batch_size = 10
    total = len(chunks)
    for i in range(0, total, batch_size):
        batch = chunks[i : i + batch_size]
        vectorstore.add_documents(batch)
        print(f"Добавлено {min(i + batch_size, total)} из {total} фрагментов")

    return vectorstore

if __name__ == "__main__":
    vs = build_vectorstore()
    print(f"Проиндексировано фрагментов: {vs._collection.count()}")