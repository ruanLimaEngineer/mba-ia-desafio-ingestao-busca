# Ingestão e Busca Semântica com LangChain e PostgreSQL

Ingestão de um PDF em PostgreSQL + pgVector e chat via CLI que responde **somente** com base no conteúdo do PDF.

- Python + LangChain
- PostgreSQL + pgVector (Docker Compose)
- Embeddings e LLM: Google Gemini
- Chunks de 1000 caracteres, overlap de 150, busca com `k=10`

## Pré-requisitos

- Python 3.12 (as versões fixadas em `requirements.txt` não têm wheels para o 3.14)
- Docker e Docker Compose
- Chave de API do Google AI Studio: https://aistudio.google.com/apikey

## Como executar

```bash
# 1. ambiente virtual e dependências
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. variáveis de ambiente
cp .env.example .env
# edite o .env e preencha GOOGLE_API_KEY, GOOGLE_EMBEDDING_MODEL e GOOGLE_LLM_MODEL

# 3. banco de dados
docker compose up -d

# 4. ingestão do PDF
python src/ingest.py

# 5. chat
python src/chat.py
```

### Variáveis do `.env`

| Variável | Descrição | Exemplo |
|---|---|---|
| `GOOGLE_API_KEY` | chave do Google AI Studio | (sua chave) |
| `GOOGLE_EMBEDDING_MODEL` | modelo de embeddings | `models/gemini-embedding-001` |
| `GOOGLE_LLM_MODEL` | modelo que gera a resposta | `gemini-3.5-flash-lite` |
| `DATABASE_URL` | conexão com o Postgres | `postgresql+psycopg://postgres:postgres@localhost:5432/rag` |
| `PG_VECTOR_COLLECTION_NAME` | nome da collection | `document_chunks` |
| `PDF_PATH` | caminho do PDF | `document.pdf` |

Os nomes de modelos mudam com frequência: consulte a lista atual na documentação do Google.

## Exemplo

```
PERGUNTA: Qual o faturamento da Empresa SuperTechIABrazil?
RESPOSTA: R$ 10.000.000,00

PERGUNTA: Quantos clientes temos em 2024?
RESPOSTA: Não tenho informações necessárias para responder sua pergunta.
```

## Estrutura

```
├── docker-compose.yml   Postgres 17 + pgVector
├── requirements.txt
├── .env.example
├── document.pdf         PDF ingerido
└── src/
    ├── ingest.py        lê o PDF, divide em chunks, gera embeddings e grava no pgVector
    ├── search.py        vetoriza a pergunta, busca k=10, monta o prompt e chama a LLM
    └── chat.py          loop de perguntas e respostas no terminal
```

## Observações

- A ingestão apaga e recria a collection a cada execução, então rodar de novo não duplica dados.
- A ingestão envia os chunks em lotes e espera quando atinge o limite do plano gratuito do Gemini (429), por isso pode levar cerca de um minuto.
- Se trocar o modelo de embeddings, a dimensão dos vetores muda: apague a collection (ou o volume do banco, `docker compose down -v`) e refaça a ingestão.
