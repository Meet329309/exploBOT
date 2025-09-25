# 🚀 exploBOT – The Ultimate SpaceX Chatbot

exploBOT is an AI-powered chatbot that lets you explore everything about SpaceX — launches, rockets, payloads, capsules, and more.
It combines:

RAG (Retrieval-Augmented Generation) using FAISS + SpaceX API

Groq LLM (LLaMA 3.1) for intelligent responses

Intent detection (greetings, thanks, jokes, etc.)

Interactive Gradio UI for chatting

✨ Features

✅ Ask about SpaceX rockets, launches, payloads, history
✅ Jokes, greetings, casual chat with intent-based responses
✅ RAG-powered answers (uses SpaceX API + FAISS search)
✅ Groq LLM integration for natural replies
✅ Simple & modern Gradio UI

## 📦 Installation
Clone the repo and install dependencies:
```bash
git clone https://github.com/yourusername/chatbot-project.git
cd chatbot-project
pip install -r requirements.txt
Clone the repo

git clone https://github.com/your-username/exploBOT.git
cd exploBOT

Install dependencies

pip install -r requirements.txt

Set your Groq API Key

export GROQ_API_KEY="your_api_key_here"   # Linux/Mac
setx GROQ_API_KEY "your_api_key_here"     # Windows PowerShell

🚀 Run the Chatbot
python chatbot_nlp.py

Then open the link shown in the terminal (usually http://127.0.0.1:7860/)