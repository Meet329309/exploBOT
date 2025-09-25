# chatbot_nlp.py
# Ultimate SpaceX Chatbot (RAG + Groq LLM + Intents + Gradio)

import os
import requests
import faiss # type: ignore
import numpy as np
import random
from sentence_transformers import SentenceTransformer # type: ignore
from groq import Groq # type: ignore
import gradio as gr # type: ignore

# ===============================
# Step 1: Groq API Key
# ===============================
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("Please set GROQ_API_KEY as an environment variable.")
client = Groq(api_key=GROQ_API_KEY)

# ===============================
# Step 2: Fetch SpaceX API Data
# ===============================
def fetch_spacex_endpoint(endpoint):
    url = f"https://api.spacexdata.com/v5/{endpoint}"
    r = requests.get(url)
    if r.status_code != 200:
        return []
    return r.json()

def format_spacex_record(rec, endpoint):
    if endpoint == "launches":
        return f"Launch: {rec.get('name','N/A')} | Date: {rec.get('date_utc','N/A')} | Rocket: {rec.get('rocket','N/A')} | Success: {rec.get('success','N/A')} | Details: {rec.get('details','No details')}"
    if endpoint == "rockets":
        return f"Rocket: {rec.get('name','N/A')} | Type: {rec.get('type','N/A')} | Stages: {rec.get('stages','N/A')} | Description: {rec.get('description','No details')}"
    if endpoint == "payloads":
        return f"Payload: {rec.get('name','N/A')} | Type: {rec.get('type','N/A')} | Mass: {rec.get('mass_kg','N/A')} kg | Orbit: {rec.get('orbit','N/A')}"
    if endpoint == "capsules":
        return f"Capsule: {rec.get('serial','N/A')} | Type: {rec.get('type','N/A')} | Status: {rec.get('status','N/A')} | Details: {rec.get('details','No details')}"
    return f"{endpoint.upper()} DATA: {rec}"

# Collect all documents
documents = []
ALL_ENDPOINTS = [
    "launches", "rockets", "payloads", "capsules",
    "crew", "cores", "dragons", "landpads",
    "launchpads", "ships", "starlink",
    "company", "history", "roadster"
]

for ep in ALL_ENDPOINTS:
    data = fetch_spacex_endpoint(ep)
    if isinstance(data, dict):
        data = [data]
    documents += [format_spacex_record(r, ep) for r in data]

if len(documents) == 0:
    documents = ["SpaceX is a private aerospace company founded by Elon Musk in 2002."]

# ===============================
# Step 3: Embeddings + FAISS
# ===============================
model = SentenceTransformer('all-MiniLM-L6-v2')
doc_embeddings = model.encode(documents).astype("float32")

index = faiss.IndexFlatL2(doc_embeddings.shape[1])
index.add(doc_embeddings)

def retrieve_rag(query, top_k=5):
    query_vec = model.encode([query]).astype("float32")
    D, I = index.search(query_vec, top_k)
    return [documents[i] for i in I[0]]

# ===============================
# Step 4: Groq LLM Answer Generation
# ===============================
def generate_llm_answer_groq(query, context_chunks):
    context_text = "\n".join(context_chunks)
    prompt = f"Answer the SpaceX question using the context below:\n\nContext: {context_text}\n\nQuestion: {query}\nAnswer:"

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": "You are a knowledgeable assistant for SpaceX-related questions."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2,
        max_tokens=500
    )
    return response.choices[0].message.content.strip()

# ===============================
# Step 5: Intent-based Responses
# ===============================
intents = {
    "intents": [
        {"tag": "greeting", "patterns": ["hi","hello","hey"], "responses": ["Hi there!", "Hello! Ready for space?"]},
        {"tag": "goodbye", "patterns": ["bye","goodbye"], "responses": ["Goodbye! 🚀", "See you soon!"]},
        {"tag": "thanks", "patterns": ["thanks","thank you"], "responses": ["You're welcome!", "Anytime!"]},
        {"tag": "joke_request", "patterns": ["joke","funny"], "responses": ["Why did the rocket break up with the satellite? It needed space!"]}
    ]
}

def check_intent(user_input):
    user_input_lower = user_input.lower()
    for intent in intents["intents"]:
        for pattern in intent["patterns"]:
            if pattern in user_input_lower:
                return random.choice(intent["responses"])
    return None

# ===============================
# Step 6: Chat Function
# ===============================
def chatbot_response(user_input):
    intent_resp = check_intent(user_input)
    if intent_resp:
        return intent_resp

    chunks = retrieve_rag(user_input, top_k=5)
    answer = generate_llm_answer_groq(user_input, chunks)
    return answer

# ===============================
# Step 7: Gradio UI
# ===============================
iface = gr.Interface(
    fn=chatbot_response,
    inputs=gr.Textbox(lines=2, placeholder="Ask me about SpaceX..."),
    outputs=gr.Textbox(label="Chatbot Response", lines=5),
    title="Welcome to exploBOT🚀",
    description="Ask me anything about SpaceX rockets, launches, payloads, or just chat casually!"
)

if __name__ == "__main__":
    iface.launch()
