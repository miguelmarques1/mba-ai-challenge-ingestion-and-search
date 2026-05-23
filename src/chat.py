from search import search_prompt
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

def main():
    chain = RunnableLambda(search_prompt)

    print("Chat iniciado. Digite 'Sair' para encerrar.\n")
    while True:
        question = input("Você: ")

        if question.lower() == "sair":
            print("Encerrando chat...")
            break

        answer = chain.invoke({"question": question})

        print(f"Bot: {answer}\n")

if __name__ == "__main__":
    main()