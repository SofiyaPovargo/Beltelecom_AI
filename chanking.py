from langchain_groq import ChatGroq
from langchain.vectorstores import FAISS
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import os
from dotenv import load_dotenv
import re
import numpy as np
import pandas as pd
from FlagEmbedding import FlagModel

def process_documents_with_chunks(documents, chunk_size=1024, overlap=80):
    """
    Проходимся по документам, извлекаем текст и сразу делим на чанки.
    Возвращаем список чанков с метаданными.
    """
    all_chunks = []
    
    for doc in documents:
        content = doc.get('content', '')
        if not content or len(content) < 50:
            continue

        # Разбиение на предложения
        sentences = re.split(r'(?<=[.!?])\s+', content)
        current_chunk = ""
        chunks = []

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            if len(current_chunk) + len(sentence) < chunk_size:
                current_chunk += sentence + " "
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence + " "

        if current_chunk:
            chunks.append(current_chunk.strip())

        # Объединяем слишком короткие чанки
        merged_chunks = []
        i = 0
        while i < len(chunks):
            if i < len(chunks)-1 and len(chunks[i]) < 100:
                merged_chunks.append(chunks[i] + " " + chunks[i+1])
                i += 2
            else:
                merged_chunks.append(chunks[i])
                i += 1

        # Сохраняем каждый чанк с метаданными документа
        for idx, chunk in enumerate(merged_chunks):
            all_chunks.append({
                'doc_id': f"{doc.get('filename', 'doc')}_{idx}",
                'document_title': doc.get('title', 'No title'),
                'chunk_number': idx,
                'chunk_text': chunk,
                'document_url': doc.get('url', ''),
                'content_length': len(content)
            })
    
    print(f"📊 Всего чанков: {len(all_chunks)}")
    return all_chunks


# ------------------------------
# 1. Чтение файла
# ------------------------------
filename = "dataset_beltel.txt"
with open(filename, 'r', encoding='utf-8') as f:
    content = f.read()

# ------------------------------
# 2. Функция разбиения на чанки
# ------------------------------
def split_into_chunks(text, chunk_size=1024, overlap=80):
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(current_chunk) + len(sentence) < chunk_size:
            current_chunk += sentence + " "
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = sentence + " "
    
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    # Объединяем слишком короткие чанки
    merged_chunks = []
    i = 0
    while i < len(chunks):
        if i < len(chunks) - 1 and len(chunks[i]) < 100:
            merged_chunks.append(chunks[i] + " " + chunks[i+1])
            i += 2
        else:
            merged_chunks.append(chunks[i])
            i += 1
    
    return merged_chunks

# ------------------------------
# 3. Создаем чанки
# ------------------------------
chunks = split_into_chunks(content)
print(f"📊 Всего чанков: {len(chunks)}")

# ------------------------------
# 4. Сохраняем в CSV с метаданными
# ------------------------------
knowledge_base = []
for idx, chunk in enumerate(chunks):
    knowledge_base.append({
        'doc_id': f"dataset_{idx}",
        'document_title': "dataset",
        'chunk_number': idx,
        'chunk_text': chunk,
        'content_length': len(chunk)
    })

df = pd.DataFrame(knowledge_base)
df.to_csv("dataset_chunks.csv", index=False, encoding='utf-8')
print("💾 Чанки сохранены в dataset_chunks.csv")

