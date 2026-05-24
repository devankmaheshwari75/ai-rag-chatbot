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


def get_rag_chain():
    embeddings = OllamaEmbeddings(model ="nomic-embed-text")
    vectorstore = FAISS.load_local("vectorstore/faiss_index" ,embeddings=embeddings ,  allow_dangerous_deserialization= True)
    
    
    retriever  = vectorstore.as_retriever(
        search_type = "similarity",
        search_kwargs={"k" :3}
    )
    
    llm = ChatGroq(
        
        model="llama-3.1-8b-instant",
        temperature=0
        
    )
    
    prompt = ChatPromptTemplate.from_template(
    """
    You are a helpful Ai Assistant . Answer the question only with the give conttext only . If the answer is not present in the context , say  "I dont know the answer from the given notes"
    
    
    Context: 
    {context}
    
    Question:
    {question}
    """
    )
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    

    chain =({
        "context" : retriever | format_docs,
        "question" : lambda x:x
        
    } | prompt | llm |StrOutputParser())
    


    return chain

        
    
   