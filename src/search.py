import os

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector

load_dotenv()

PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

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

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""

TOP_K = 10


def search_prompt(question=None):
    """Retorna uma função `ask(pergunta) -> str`, ou None se a configuração falhar.

    Passos por pergunta: vetorizar -> buscar k=10 no pgVector -> montar o prompt
    -> chamar a LLM -> devolver a resposta.
    """
    required = ["GOOGLE_API_KEY", "GOOGLE_EMBEDDING_MODEL", "GOOGLE_LLM_MODEL",
                "DATABASE_URL", "PG_VECTOR_COLLECTION_NAME"]
    missing = [n for n in required if not os.getenv(n)]
    if missing:
        print(f"Variáveis de ambiente ausentes no .env: {', '.join(missing)}")
        return None

    try:
        embeddings = GoogleGenerativeAIEmbeddings(model=os.getenv("GOOGLE_EMBEDDING_MODEL"))
        store = PGVector(
            embeddings=embeddings,
            collection_name=os.getenv("PG_VECTOR_COLLECTION_NAME"),
            connection=os.getenv("DATABASE_URL"),
            use_jsonb=True,
        )
        llm = ChatGoogleGenerativeAI(model=os.getenv("GOOGLE_LLM_MODEL"), temperature=0)
    except Exception as exc:
        print(f"Falha ao inicializar a busca: {exc}")
        return None

    prompt = PromptTemplate(input_variables=["contexto", "pergunta"], template=PROMPT_TEMPLATE)

    def ask(pergunta: str) -> str:
        results = store.similarity_search_with_score(pergunta, k=TOP_K)
        contexto = "\n\n".join(doc.page_content for doc, _score in results)
        answer = llm.invoke(prompt.format(contexto=contexto, pergunta=pergunta))
        content = answer.content
        if isinstance(content, list):  # alguns modelos devolvem blocos
            content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
        return content.strip()

    if question is not None:
        return ask(question)
    return ask
