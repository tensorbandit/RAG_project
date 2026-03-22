import os
import sys
import json
import re
import numpy as np
import requests
import telebot
import threading
from typing import List, Dict, Any

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from openai import OpenAI

QDRANT_PORT = 6333
QDRANT_URL = f"http://127.0.0.1:{QDRANT_PORT}"

# Конфигурация

assert len(sys.argv) == 2
model_id = int(sys.argv[1])

if model_id == 0:
    embed_model_name = "BAAI/bge-small-en-v1.5"
    collection_name = "bge_small_embeds" 
elif model_id == 1:
    embed_model_name = "sergeyzh/rubert-mini-frida"
    collection_name = "rubert_mini_frida_embeds" 
elif model_id == 2:
    embed_model_name = "deepvk/USER2-small"
    collection_name = "user2_small_embeds" 
elif model_id == 3:
    embed_model_name = "ai-forever/ru-en-RoSBERTa"
    collection_name = "rosberta_embeds" 
elif model_id == 4:
    embed_model_name = "ai-forever/sbert_large_mt_nlu_ru"
    collection_name = "sbert_large_embeds" 
else:
    raise ValueError("unsupported model_id")


# Qdrant клиент
qdrant = QdrantClient(
    host="localhost",
    port=QDRANT_PORT
)

# Эмбеддинги
embedder = SentenceTransformer(embed_model_name)

# retrieve gen
def retrieve(query: str, top_k: int = 10):
    """Функция поиска релевантных чанков"""
    qvec = embedder.encode([query], normalize_embeddings=True)[0].tolist()

    headers = {"Content-Type": "application/json"}

    payload = {
        "vector": qvec,
        "limit": top_k,
        "with_payload": True,
        "with_vector": False,
    }

    r = requests.post(
        f"{QDRANT_URL}/collections/{collection_name}/points/search",
        json=payload,
        headers=headers,
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["result"]

hits = retrieve("Какие навыки нужно развивать, чтобы стать бэкенд разработчиком?", top_k=10)

for i, h in enumerate(hits, 1):
    print(f"\n#{i} score={h['score']:.4f} chunk_id={h['payload'].get('chunk_id')}")
    print(h["payload"]["text"][:300])


def generate_rag_answer(question: str, hits, model: str = "qwen3:0.6b") -> str:
    """Генерация ответа на основе найденных чанков"""
    context = "\n\n".join(
        f"[chunk {h['payload'].get('chunk_id')}] {h['payload']['text']}"
        for h in hits
    )

    rag_prompt = f"""Ты карьерный ассистент. Отвечай на вопрос, опираясь на контекст ниже. Выдавай 5-7 навыков из контекста и давай к ним пояснение строго из контекста.
Если в контексте нет ответа — честно скажи, что информации недостаточно и предложи 2–3 уточняющих вопроса.

Контекст:
{context}

Вопрос:
{question}
"""

    response = requests.post(
    "http://localhost:11434/api/generate",
    json={
        "model": model,
        "prompt": rag_prompt,
        "stream": False
    }
    )

    resp = response.json()["response"]
    return resp

def answer(question: str, top_k: int = 8, model: str = "qwen3:0.6b") -> str:
    """Основная функция для получения ответа"""
    hits = retrieve(question, top_k=top_k)

    if not hits:
        return "Я не нашёл релевантных знаний в базе. Попробуй переформулировать вопрос."

    return generate_rag_answer(question, hits, model)

print(generate_rag_answer("Какие навыки нужно развивать, чтобы стать бэкенд разработчиком?", hits=hits))
