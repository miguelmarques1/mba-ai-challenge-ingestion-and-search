from utils import get_pgvector_store, get_llm
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_core.messages import trim_messages

PROMPT_TEMPLATE = """
CONTEXTO:
{context}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

RESPONDA A "PERGUNTA DO USUÁRIO"
"""

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", PROMPT_TEMPLATE),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)


def prepare_input(payload: dict) -> dict:
    raw_history = payload.get("history", [])
    trimmed = trim_messages(
        raw_history,
        token_counter=len,
        max_tokens=2,
        strategy="last",
        start_on="human",
        include_system=True,
        allow_partial=False,
    )
    return {"question": payload.get("question"), "history": trimmed, "context": payload.get("context")}


store = get_pgvector_store()
model = get_llm()
chain = RunnableLambda(prepare_input) | prompt | model | StrOutputParser()


def search_prompt(input: dict):
    question = input.get("question")
    history = input.get("history")
    results = store.similarity_search_with_score(question, k=10)
    return chain.invoke({"question": question, "context": results, "history": history})
