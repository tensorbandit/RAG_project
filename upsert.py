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

from functools import partial
from tqdm import tqdm

QDRANT_PORT = 6333
QDRANT_URL = f"http://127.0.0.1:{QDRANT_PORT}"

# Конфигурация

assert len(sys.argv) == 4
model_id = int(sys.argv[1])

if model_id == 0:
    embed_model_name = "BAAI/bge-small-en-v1.5"
    collection_name = "bge_small_embeds"
    embedding_dim = 384
elif model_id == 1:
    embed_model_name = "sergeyzh/rubert-mini-frida"
    collection_name = "rubert_mini_frida_embeds" 
    embedding_dim = 312
elif model_id == 2:
    embed_model_name = "deepvk/USER2-small"
    collection_name = "user2_small_embeds" 
    embedding_dim = 384
elif model_id == 3:
    embed_model_name = "ai-forever/ru-en-RoSBERTa"
    collection_name = "rosberta_embeds" 
    embedding_dim = 1024
elif model_id == 4:
    embed_model_name = "ai-forever/sbert_large_mt_nlu_ru"
    collection_name = "sbert_large_embeds" 
    embedding_dim = 1024
else:
    raise ValueError("unsupported model_id")

assert model_id == 3 # best

query_building_id = int(sys.argv[2])
assert query_building_id == -1 # inconsequential

chunking_id = int(sys.argv[3])

def sentence_split(documents):
    splitter = SentenceSplitter(chunk_size=256, chunk_overlap=80)
    nodes = splitter.get_nodes_from_documents(documents)
    texts = [n.text for n in nodes]
    # print("Chunks (nodes):", len(texts))
    # print(texts[0][:300])
    return texts

summary_prompt = "Ты — ассистент, который дает очень краткое описание текстовых чанков. \
На входе: текстовый чанк. \
Задача: сгененировать КРАТКОЕ описание, выделив в него основные идеи и контекстную информацию из чанка. Саммари должно получиться ЗНАЧИТЕЛЬНО меньше самого чанка. \
Не добавляй информацию, которой нет в чанке. \
Текст чанка: '{chunk_text}' \
Саммари:"

def summarize_chunk(model:str, chunk_text:str):
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model,
            "prompt": summary_prompt.format(chunk_text=chunk_text),
            "stream": False
        }
    )
    return response.json()["response"]

summarize_chunk_text = partial(summarize_chunk, model="qwen3:0.6b")

def summarize_prompt(documents):
    texts = sentence_split(documents)
    texts = [text + "\n Summary: " + summarize_chunk_text(chunk_text=text) for text in tqdm(texts)]
    return texts

def context_prompt(documents):
    texts = sentence_split(documents)
    chunks = []
    for i, text in tqdm(enumerate(texts)):
        chunk = text
        if i > 0:
            chunk += "\n Previous Summary: " + summarize_chunk_text(chunk_text=texts[i - 1])
        if i < len(texts) - 1:
            chunk += "\n Next Summary: " + summarize_chunk_text(chunk_text=texts[i + 1])
    chunks.append(chunk)
    return chunks

if chunking_id == 0:
    # sentence splitter
    chunking_func = sentence_split
elif chunking_id == 1:
    # summary enrichment
    chunking_func = summarize_prompt
    collection_name += "_summary_enrichment"
elif chunking_id == 2:
    # context enrichment
    collection_name += "_context_enrichment"
    chunking_func = context_prompt

# Qdrant клиент
qdrant = QdrantClient(
    host="localhost",
    port=QDRANT_PORT
)

# Создание коллекции если не существует
qdrant.delete_collection(collection_name=collection_name)
existing = [c.name for c in qdrant.get_collections().collections]

if collection_name not in existing:
    qdrant.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(size=embedding_dim, distance=models.Distance.COSINE),
    )
print("Collection:", collection_name)
     
# Загрузка документа
documents = SimpleDirectoryReader(input_files=["data.txt"]).load_data()
print("Loaded documents:", len(documents))
print(documents[0].text[:300])

# Чанкинг
texts = chunking_func(documents)

# Эмбеддинги
embedder = SentenceTransformer(embed_model_name)

vectors = embedder.encode(
    texts,
    normalize_embeddings=True,
    batch_size=64,
    show_progress_bar=True,
)

# Подготовка точек для Qdrant
points = [
    models.PointStruct(
        id=idx,
        vector=vectors[idx].tolist(),
        payload={"text": texts[idx], "chunk_id": idx, "source": "text.txt"},
    )
    for idx in range(len(texts))
]

# Загрузка в Qdrant
qdrant.upsert(collection_name=collection_name, points=points)
print("Upserted:", len(points))

