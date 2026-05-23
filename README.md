# Desafio MBA Engenharia de Software com IA - Full Cycle

Pipeline de RAG (Retrieval-Augmented Generation) que ingere documentos PDF, armazena seus embeddings em um banco vetorial (PGVector) e permite consultas em linguagem natural via chat interativo no terminal.

## Arquitetura

```
PDF  →  [ingest.py]  →  PGVector (PostgreSQL)
                               ↓
Usuário  →  [chat.py]  →  [search.py]  →  Google Gemini  →  Resposta
```

| Componente | Responsabilidade |
|---|---|
| `src/ingest.py` | Carrega o PDF, divide em chunks e grava embeddings no PGVector |
| `src/search.py` | Busca por similaridade e gera resposta com o LLM |
| `src/chat.py` | Interface de chat interativo no terminal |
| `src/utils.py` | Utilitários compartilhados: LLM, embeddings, conexão com o banco |

## Pré-requisitos

- Python 3.11+
- Docker e Docker Compose
- Chave de API do Google (Google AI Studio)

## Configuração

### 1. Clone e instale as dependências

```bash
git clone <url-do-repositorio>
cd mba-ia-desafio-ingestao-busca

python -m venv venv
# Windows
venv\Scripts\activate
# Linux/macOS
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure as variáveis de ambiente

Copie o arquivo de exemplo e preencha os valores:

```bash
cp .env.example .env
```

```env
GOOGLE_API_KEY=sua_chave_aqui
GOOGLE_MODEL=gemini-2.0-flash
GOOGLE_EMBEDDING_MODEL=gemini-embedding-001

DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/rag
PG_VECTOR_COLLECTION_NAME=documentos

PDF_PATH=./document.pdf
```

### 3. Suba o banco de dados

```bash
docker compose up -d
```

Isso inicia o PostgreSQL com a extensão `pgvector` já habilitada.

## Execução

### Passo 1 — Ingestão do PDF

Processa o PDF, gera os embeddings e grava no banco vetorial:

```bash
cd src
python ingest.py
```

### Passo 2 — Chat interativo

Inicia o chat no terminal. Digite sua pergunta e pressione Enter; digite `sair` para encerrar:

```bash
cd src
python chat.py
```

```
Chat iniciado. Digite 'Sair' para encerrar.

Você: O que o documento fala sobre X?
Bot: ...

Você: sair
Encerrando chat...
```

O modelo responde **somente com base no conteúdo do PDF**. Se a informação não estiver no documento, ele informa que não há dados suficientes para responder.

## Variáveis de ambiente

| Variável | Descrição | Padrão |
|---|---|---|
| `GOOGLE_API_KEY` | Chave de API do Google AI Studio | — |
| `GOOGLE_MODEL` | Modelo Gemini para geração de texto | — |
| `GOOGLE_EMBEDDING_MODEL` | Modelo para geração de embeddings | `gemini-embedding-001` |
| `DATABASE_URL` | URL de conexão com o PostgreSQL | `postgresql+psycopg://postgres:postgres@localhost:5432/rag` |
| `PG_VECTOR_COLLECTION_NAME` | Nome da coleção no PGVector | — |
| `PDF_PATH` | Caminho para o arquivo PDF a ser ingerido | — |

## Tecnologias

- [LangChain](https://python.langchain.com/) — orquestração do pipeline RAG
- [Google Gemini](https://ai.google.dev/) — LLM e embeddings
- [PGVector](https://github.com/pgvector/pgvector) — busca vetorial no PostgreSQL
- [Docker](https://www.docker.com/) — banco de dados em contêiner
