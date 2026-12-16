# YouTube RAG Chatbot 🎥

A Retrieval-Augmented Generation (RAG) chatbot that allows users to ask questions about YouTube videos and receive context-aware answers based on their transcripts.

## Features

- Extract transcripts from YouTube videos.
- Split transcripts into smaller chunks.
- Generate embeddings using Google Gemini or Hugging Face BGE-M3.
- Store and retrieve relevant chunks using FAISS.
- Generate answers using Groq LLM.
- Interactive chat interface built with Streamlit.
- Support for multilingual embeddings using BGE-M3.

## Tech Stack

- Python
- Streamlit
- LangChain
- Google Gemini Embeddings (optional)
- Hugging Face (BAAI/bge-m3)
- FAISS
- Groq API
- YouTube Transcript API

## Architecture

YouTube URL → Transcript Extraction → Text Splitting → Embeddings → FAISS Vector Store → Retriever → Groq LLM → Answer

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/youtube-rag-chatbot.git
```

### 2. Navigate to the project directory

```bash
cd youtube-rag-chatbot
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API keys

Create a `.env` file in the project root directory.

```env
GROQ_API_KEY=your_groq_api_key
GOOGLE_API_KEY=your_google_api_key
```

You can obtain your API keys from:

- Groq: https://console.groq.com/keys
- Google AI Studio: https://aistudio.google.com/apikey

**Note:** The Google API key is only required if you choose Gemini embeddings. BGE-M3 does not require a Google API key.

## Embedding Models

You can choose either of the following embedding models.

### Option 1: Google Gemini Embeddings

Gemini embeddings are generated through Google's API, so an internet connection and a valid Google API key are required.

**Install the integration:**

```bash
pip install langchain-google-genai
```

**Import:**

```python
from langchain_google_genai import GoogleGenerativeAIEmbeddings
```

**Initialize the embedding model:**

```python
embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)
```

Make sure your Google API key is configured in your `.env` file.

### Option 2: Hugging Face BGE-M3

BGE-M3 is a multilingual embedding model that runs locally on your machine. It does not require a Google API key or paid embedding API.

**Install the integration:**

```bash
pip install langchain-huggingface sentence-transformers
```

**Import:**

```python
from langchain_huggingface import HuggingFaceEmbeddings
```

**Initialize the embedding model:**

```python
embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={"device": "cuda"},
    encode_kwargs={"normalize_embeddings": True}
)
```

For systems without a compatible NVIDIA GPU, replace `"cuda"` with `"cpu"`.

**Note:** The model is downloaded locally the first time it is used. It requires sufficient RAM or GPU memory.

## How It Works

1. Enter a YouTube video URL.
2. The application extracts the available transcript.
3. The transcript is divided into smaller chunks.
4. The selected embedding model converts chunks into vectors.
5. FAISS stores the embeddings for similarity search.
6. When a user asks a question, relevant chunks are retrieved.
7. The retrieved context and question are passed to the Groq LLM.
8. The chatbot generates and streams the answer.

## Run the Application

```bash
streamlit run app.py
```

## Future Improvements

- Support for multiple videos.
- Improved retrieval techniques.
- Video timestamp-based answers.
- Conversation memory.

## Author

Gaurav