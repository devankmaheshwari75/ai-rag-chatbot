from chain import get_rag_chain

chain  = get_rag_chain()

print("rag notes chatbopt started")
print("Type exit to stop . \n")


while True:
    question = input("Ask question : ")
    if question.lower() == "exit" :
        break
    answer = chain.invoke(question)
    
    print("\nAnswer:")
    print(answer)
    
    
    print("-"*50)