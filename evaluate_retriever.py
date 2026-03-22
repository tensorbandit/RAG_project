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

import time

QDRANT_PORT = 6333
QDRANT_URL = f"http://127.0.0.1:{QDRANT_PORT}"

# Конфигурация

assert len(sys.argv) == 4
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

assert model_id == 3 # best
query_building_id = int(sys.argv[2])

def identity_enhance(model:str, prompt:str):
    return prompt

def generate_answer(model:str, prompt:str):
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False
        }
    )
    return response.json()["response"]

rewriting_prompt = "Ты — ассистент, который переписывает пользовательский запрос для поиска по базе знаний. \
Перепиши его так, чтобы сохранить смысл и добавить контекст для точного поиска, но не добавляй лишней информации. \
Пользовательский запрос: '{prompt}' \
Переписанный запрос:"

def rewrite_query(model:str, prompt:str):
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model,
            "prompt": rewriting_prompt.format(prompt=prompt),
            "stream": False
        }
    )
    return response.json()["response"]

def combined_query(model:str, prompt:str):
    return generate_answer(model, rewrite_query(model, prompt))

if query_building_id == 0:
    enhance_query = partial(identity_enhance, model="qwen3:0.6b")
elif query_building_id == 1:
    # hyde
    enhance_query = partial(generate_answer, model="qwen3:0.6b")
elif query_building_id == 2:
    # LLM query rewriting
    enhance_query = partial(rewrite_query, model="qwen3:0.6b")
elif query_building_id == 3:
    # hyde + LLM query rewriting
    enhance_query = partial(combined_query, model="qwen3:0.6b")

chunking_id = int(sys.argv[3])

if chunking_id == 1:
    # summary enrichment
    collection_name += "_summary_enrichment"
elif chunking_id == 2:
    # context enrichment
    collection_name += "_context_enrichment"

# Qdrant клиент
qdrant = QdrantClient(
    host="localhost",
    port=QDRANT_PORT
)

# Создание коллекции если не существует
existing = [c.name for c in qdrant.get_collections().collections]
if collection_name not in existing:
    qdrant.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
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
    print(resp)
    return resp

def answer(question: str, top_k: int = 8, model: str = "qwen3:0.6b") -> str:
    """Основная функция для получения ответа"""
    hits = retrieve(question, top_k=top_km)

    if not hits:
        return "Я не нашёл релевантных знаний в базе. Попробуй переформулировать вопрос."

    return generate_rag_answer(question, hits, model)

# evaluate

from ragas.metrics import (
    context_recall,
    context_precision
)
import json
from langchain_community.llms import Ollama
from ragas.llms import LangchainLLMWrapper
from datasets import Dataset
from ragas import evaluate, RunConfig

llm = Ollama(
    model="qwen3:0.6b",
    temperature=0
)
ragas_llm = LangchainLLMWrapper(llm)

with open("test_dataset.json", "r") as f:
    data = json.loads(f.read())

questions = []
answers = []
contexts_list = []
ground_truths = []

for item in data:
    q = item["question"]
    enh_q = enhance_query(prompt=q)
    gt = item["reference_answer"]

    hits = retrieve(enh_q)
    contexts = [elem["payload"]["text"] for elem in hits]
    # answer = generate_rag_answer(q, hits)
    answer = "NO ANSWER"

    questions.append(q)
    answers.append(answer)
    contexts_list.append(contexts)
    ground_truths.append(gt)

ragas_dataset = Dataset.from_dict({
    "question": questions,
    "answer": answers,
    "contexts": contexts_list,
    "ground_truth": ground_truths,
})

start_t = time.time()

result_ragas = evaluate(
    ragas_dataset,
    metrics=[
        context_recall,
        context_precision
    ],
    llm=ragas_llm,
    run_config=RunConfig(timeout=60, max_workers=1)
)

end_t = time.time()
ragas_metrics = result_ragas.scores[0].keys()
result = {
    metric: np.nanmean([elem[metric] for elem in result_ragas.scores]).item()
    for metric in ragas_metrics
}
result["latency"] = end_t - start_t

print(result)

