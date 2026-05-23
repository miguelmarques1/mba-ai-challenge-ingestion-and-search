from dotenv import load_dotenv
load_dotenv()

from search import search_prompt
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables import RunnableWithMessageHistory, RunnableLambda

session_store: dict[str, InMemoryChatMessageHistory] = {}
def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in session_store:
        session_store[session_id] = InMemoryChatMessageHistory()
    return session_store[session_id]

def main():
    chain = RunnableLambda(search_prompt)
    conversational_chain = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="question",
        history_messages_key="history"
    )
    config = {"configurable": {"session_id": "demo_session"}}

    print("Chat iniciado. Digite 'Sair' para encerrar.\n")
    while True:
        question = input("Você: ")

        if question.lower() == "sair":
            print("Encerrando chat...")
            break

        answer = conversational_chain.invoke({"question": question}, config=config)

        print(f"Bot: {answer}\n")

if __name__ == "__main__":
    main()