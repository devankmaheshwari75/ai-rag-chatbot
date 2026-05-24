# RAG Notes Chatbot

A simple command-line RAG chatbot built with **LangChain**, **FAISS**, **Ollama Embeddings**, and **Groq LLM**.  
The chatbot answers questions from your own notes stored in a text file. It first converts the notes into embeddings, stores them in a FAISS vector database, retrieves the most relevant chunks, and then sends that context to an LLM to generate an answer.

---

## Project Overview

This project is a beginner-friendly Retrieval-Augmented Generation chatbot. It is designed to help you understand the basic RAG pipeline:

1. Load notes from a text file.
2. Split the text into smaller chunks.
3. Convert chunks into embeddings using Ollama.
4. Store embeddings inside a FAISS vector store.
5. Retrieve relevant chunks for a user question.
6. Send the retrieved context to a Groq-hosted LLM.
7. Generate an answer based only on the provided notes.

The chatbot runs in the terminal and accepts questions until the user types `exit`.

---

## Features

- Load custom notes from a `.txt` file.
- Split large text into smaller overlapping chunks.
- Create embeddings using Ollama's `nomic-embed-text` model.
- Store and search embeddings using FAISS.
- Use Groq's `llama-3.1-8b-instant` model for answering questions.
- Retrieve top matching chunks using similarity search.
- Answer only from the given notes.
- Simple terminal-based chatbot interface.

---

## Tech Stack

| Tool / Library | Purpose |
|---|---|
| Python | Main programming language |
| LangChain | Building the RAG pipeline |
| FAISS | Local vector database for similarity search |
| Ollama | Running local embedding model |
| nomic-embed-text | Embedding model used through Ollama |
| Groq | LLM provider |
| llama-3.1-8b-instant | Chat model used for answer generation |
| python-dotenv | Loading environment variables from `.env` |

---

## Folder Structure

```text
RAG_NOTES_CHATBOT/
│
├── app.py
├── chain.py
├── ingest.py
├── requirements.txt
├── .gitignore
│
├── data/
│   └── genai_notes.txt
│
└── vectorstore/
    └── faiss_index/
        ├── index.faiss
        └── index.pkl
```

### Important Files

| File | Description |
|---|---|
| `app.py` | Starts the terminal chatbot and takes user input. |
| `chain.py` | Builds the RAG chain using retriever, prompt, LLM, and output parser. |
| `ingest.py` | Loads notes, splits them into chunks, creates embeddings, and saves FAISS vector store. |
| `data/genai_notes.txt` | Text file containing the notes used by the chatbot. |
| `vectorstore/faiss_index/` | Stores the generated FAISS vector database. |
| `requirements.txt` | Contains required Python packages. |
| `.env` | Stores secret keys like `GROQ_API_KEY`. This file should not be pushed to GitHub. |

---

## How the Project Works

### 1. Document Loading

The project loads the notes from:

```text
data/genai_notes.txt
```

This is done using LangChain's `TextLoader`.

```python
txt_loader = TextLoader("data/genai_notes.txt", encoding="utf-8")
docs = txt_loader.load()
```

---

### 2. Text Splitting

Large text is split into smaller chunks using `RecursiveCharacterTextSplitter`.

```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
```

- `chunk_size=1000` means each chunk will try to contain around 1000 characters.
- `chunk_overlap=200` means every chunk shares 200 characters with the next chunk.
- Overlap helps avoid losing context between chunks.

---

### 3. Embedding Generation

Each chunk is converted into a numerical vector using Ollama embeddings.

```python
embeddings = OllamaEmbeddings(model="nomic-embed-text")
```

Embeddings help the computer understand semantic similarity. For example, questions related to “LangChain” should match chunks that explain LangChain, even if the exact same words are not used.

---

### 4. Vector Store Creation

The embeddings are stored locally using FAISS.

```python
vectorStore = FAISS.from_documents(chunks, embeddings=embeddings)
vectorStore.save_local("vectorstore/faiss_index")
```

After this step, the project creates a local vector database inside:

```text
vectorstore/faiss_index/
```

---

### 5. Retrieval

When the user asks a question, FAISS searches for the most relevant chunks.

```python
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)
```

Here, `k=3` means the chatbot retrieves the top 3 most relevant chunks from the notes.

---

### 6. Prompt Creation

The retrieved chunks are added to a prompt.

```python
prompt = ChatPromptTemplate.from_template(
    """
    You are a helpful AI Assistant. Answer the question only with the given context only.
    If the answer is not present in the context, say "I don't know the answer from the given notes".

    Context:
    {context}

    Question:
    {question}
    """
)
```

This instruction prevents the model from answering outside the uploaded notes.

---

### 7. Answer Generation

The final context and question are sent to Groq's LLM.

```python
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)
```

The final chain looks like this:

```python
chain = (
    {
        "context": retriever | format_docs,
        "question": lambda x: x
    }
    | prompt
    | llm
    | StrOutputParser()
)
```

---

## Requirements

Before running this project, make sure you have:

- Python 3.10 or higher
- A Groq API key
- Ollama installed on your system
- `nomic-embed-text` model downloaded in Ollama

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/RAG_NOTES_CHATBOT.git
cd RAG_NOTES_CHATBOT
```

Replace `your-username` with your actual GitHub username.

---

### 2. Create a Virtual Environment

#### Using `venv`

```bash
python -m venv venv
```

Activate the environment:

#### Windows PowerShell

```bash
venv\Scripts\activate
```

#### macOS / Linux

```bash
source venv/bin/activate
```

---

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Environment Variables

Create a `.env` file in the root folder.

```text
RAG_NOTES_CHATBOT/
└── .env
```

Add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Do not share this key publicly.  
Do not push the `.env` file to GitHub.

Your `.gitignore` should contain:

```gitignore
.env
venv/
__pycache__/
```

---

## Ollama Setup

This project uses Ollama for embeddings.

### 1. Install Ollama

Download and install Ollama from the official website.

### 2. Pull the Embedding Model

Run this command:

```bash
ollama pull nomic-embed-text
```

### 3. Check if Ollama is Running

You can check installed models using:

```bash
ollama list
```

You should see:

```text
nomic-embed-text
```

If embeddings do not work, make sure Ollama is running in the background.

---

## How to Run the Project

### Step 1: Add Your Notes

Add your learning notes inside:

```text
data/genai_notes.txt
```

Example:

```text
LangChain is a framework used to build applications with large language models.
RAG stands for Retrieval-Augmented Generation.
FAISS is a vector database used for similarity search.
```

---

### Step 2: Create the Vector Store

Run:

```bash
python ingest.py
```

This command will:

- Load the notes from `data/genai_notes.txt`
- Split the notes into chunks
- Convert chunks into embeddings
- Save the FAISS vector store locally

Expected output:

```text
Vector store created successfuly
Total chunks 15
```

The number of chunks may be different depending on the size of your notes.

---

### Step 3: Start the Chatbot

Run:

```bash
python app.py
```

Expected output:

```text
rag notes chatbopt started
Type exit to stop.

Ask question:
```

Now ask a question from your notes.

Example:

```text
Ask question: What is LangChain?
```

The chatbot will return an answer based on the retrieved notes.

To stop the chatbot, type:

```text
exit
```

---

## Example Usage

```text
rag notes chatbopt started
Type exit to stop.

Ask question: What is RAG?

Answer:
RAG stands for Retrieval-Augmented Generation. It is a technique where relevant information is retrieved from a knowledge source and then passed to an LLM to generate a grounded answer.
--------------------------------------------------

Ask question: What is FAISS?

Answer:
FAISS is used as a vector store for similarity search. It stores embeddings and helps retrieve relevant chunks based on the user's question.
--------------------------------------------------

Ask question: exit
```

---

## Main Code Explanation

### `ingest.py`

This file is responsible for preparing the vector database.

Main tasks:

- Load text documents
- Split documents into chunks
- Create embeddings
- Store embeddings in FAISS

Important function:

```python
def create_vectorstore():
    docs = load_docs()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    vectorStore = FAISS.from_documents(chunks, embeddings=embeddings)
    vectorStore.save_local("vectorstore/faiss_index")
```

Run this file whenever you update your notes.

```bash
python ingest.py
```

---

### `chain.py`

This file creates the RAG chain.

Main tasks:

- Load the FAISS vector store
- Create a retriever
- Define the LLM
- Create the prompt
- Build the final LangChain chain

Important function:

```python
def get_rag_chain():
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vectorstore = FAISS.load_local(
        "vectorstore/faiss_index",
        embeddings=embeddings,
        allow_dangerous_deserialization=True
    )
```

The same embedding model must be used while creating and loading the vector store.

---

### `app.py`

This file runs the chatbot in the terminal.

Main tasks:

- Load the RAG chain
- Take user input
- Send the question to the chain
- Print the answer
- Stop when user types `exit`

Important code:

```python
while True:
    question = input("Ask question : ")
    if question.lower() == "exit":
        break

    answer = chain.invoke(question)
    print(answer)
```

---

## When Should You Run `ingest.py` Again?

Run `python ingest.py` again whenever:

- You update `data/genai_notes.txt`
- You add new notes
- You delete old notes
- You change the embedding model
- You delete the `vectorstore/faiss_index` folder

You do not need to run `ingest.py` every time you ask a question.  
You only need to run it when your source notes change.

---

## Common Errors and Fixes

### 1. `ModuleNotFoundError: No module named 'langchain_groq'`

Install the missing package:

```bash
pip install langchain-groq
```

Or reinstall all requirements:

```bash
pip install -r requirements.txt
```

---

### 2. `GROQ_API_KEY` Error

Make sure you created a `.env` file and added:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Also make sure `.env` is in the root project folder, not inside `data/`.

---

### 3. Ollama Connection Error

Make sure Ollama is installed and running.

Check installed models:

```bash
ollama list
```

Pull the required embedding model:

```bash
ollama pull nomic-embed-text
```

---

### 4. FAISS Index Not Found

If you get an error related to missing FAISS index, run:

```bash
python ingest.py
```

This will recreate:

```text
vectorstore/faiss_index/
```

---

### 5. Bot Says It Does Not Know the Answer

This usually means the answer is not present in your notes or the retriever did not find the correct chunk.

Possible fixes:

- Add more detailed notes to `data/genai_notes.txt`
- Run `python ingest.py` again
- Increase `k` in `chain.py`

Example:

```python
search_kwargs={"k": 5}
```

---

## Security Notes

Before uploading this project to GitHub, make sure you do not push sensitive files.

Do not push:

```text
.env
venv/
__pycache__/
```

Recommended `.gitignore`:

```gitignore
.env
venv/
__pycache__/
*.pyc
```

You may choose whether to push `vectorstore/faiss_index/`.  
For learning projects, it is usually okay to regenerate it by running `python ingest.py`, so you can also ignore it:

```gitignore
vectorstore/
```

---

## Recommended Improvements

This is a simple beginner-level chatbot. You can improve it by adding:

- Streamlit UI
- PDF document loading
- Multiple file support
- Chat history
- Source document display
- Similarity score display
- Better prompt formatting
- Error handling
- Option to upload notes from UI
- Option to switch LLM models
- Option to switch vector databases

---

## Future Scope

Possible future versions of this project can include:

- Web-based chatbot using Streamlit
- PDF-based RAG chatbot
- YouTube transcript chatbot
- Website chatbot
- Multi-document RAG system
- LangGraph-based agentic RAG
- LangSmith tracing and debugging
- Deployment on cloud platforms

---

## Commands Summary

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment on Windows
venv\Scripts\activate

# Activate virtual environment on macOS/Linux
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Pull Ollama embedding model
ollama pull nomic-embed-text

# Create vector store
python ingest.py

# Run chatbot
python app.py
```

---

## Author

Created as a learning project for understanding RAG, LangChain, embeddings, FAISS vector stores, and LLM-based question answering.
Devank Maheshwari
maheshwaridevank75@gmail.com

---

## License

This project is for educational purposes. You can modify and use it for your own learning.
