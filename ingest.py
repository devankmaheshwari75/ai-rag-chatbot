from langchain_community.document_loaders import TextLoader
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq

from langchain_ollama import OllamaEmbeddings , ChatOllama
from langchain_core.output_parsers import StrOutputParser

import os 

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")


def load_docs():
    docs= []
    
    # text file load
    txt_loader  = TextLoader("data/genai_notes.txt" , encoding = "utf-8")
    
    docs.extend( txt_loader.load())
    
    
    return docs
    


def create_vectorstore():
    docs  = load_docs()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000 , chunk_overlap=200)

    chunks = splitter.split_documents(docs)
    
    embeddings = OllamaEmbeddings(model  = "nomic-embed-text")
    
    vectorStore = FAISS.from_documents(chunks, embeddings=embeddings)
    vectorStore.save_local("vectorstore/faiss_index")
    
    print("Vector store created successfuly")
    print("Total chunks" , len(chunks))
    
    vectorStore.similarity_search(query="what is langchain and what does it do ")
    

 
    
if __name__ =="__main__":
    create_vectorstore()


