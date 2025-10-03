import os
from dotenv import load_dotenv
load_dotenv()

import pinecone
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain.schema import Document
from langchain.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ---------- Helpers ----------
def safe_year(v):
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    if "." in s:
        s = s.split(".")[0]
    try:
        return int(s)
    except ValueError:
        return None

def structure_context(docs):
    out = []
    for d in docs:
        title = (str((d.metadata or {}).get("title") or "")).strip()
        genres = (str((d.metadata or {}).get("genres") or "")).strip()
        year = safe_year((d.metadata or {}).get("year"))
        overview = (d.page_content or "").strip()
        out.append(
            Document(
                page_content=overview,
                metadata={"title": title, "genres": genres, "year": year},
            )
        )
    return out

def format_docs(docs, sep="\n\n"):
    lines = []
    for d in docs:
        title = d.metadata.get("title") or ""
        year = d.metadata.get("year")
        genres = d.metadata.get("genres") or ""
        overview = d.page_content
        lines.append(
            f"Title: {title}\n"
            f"Year: {year if year is not None else ''}\n"
            f"Genres: {genres}\n"
            f"Overview: {overview}"
        )
    return sep.join(lines)

# ---------- Initialize Pinecone + VectorStore ----------
pc = pinecone.Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index(name="moviecenter")

embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_store = PineconeVectorStore(index=index, embedding=embedding)

# Retriever with MMR (diversity-aware)
retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 3, "fetch_k": 20, "lambda_mult": 0.5}
)

# Build a branch that produces the {context} string the LLM will see
context_branch = (
    retriever
    | RunnableLambda(structure_context)
    | RunnableLambda(format_docs)
)

# ---------- Prompt (strict, list-only, exactly 3) ----------
messages = [
    ("system",
     "You are an intelligent, helpful, and convincing movie recommender. "
     "Use ONLY the provided context. Give a nuanced way of how the movies fit to the user query. "
     ),
    ("human",
     "User query: {input}\n\n"
     "Use these documents as context:\n{context}\n\n"
     "Return 3 recommendations using the context.\n"
     "1. **<Title> (Year)** — 2–3 sentences.\n"
     "2. **<Title> (Year)** — 2–3 sentences.\n"
     "3. **<Title> (Year)** — 2–3 sentences.\n"
     )
]
prompt = ChatPromptTemplate.from_messages(messages)

# ---------- LLM (more budget) ----------
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash"
)

# ---------- Final chain ----------
chain = (
    {
        "input": RunnablePassthrough(),
        "context": context_branch
    }
    | prompt
    | llm
    | StrOutputParser()  # returns a string
)

# ---------- Run ----------
question = "coming-of-age drama movies"

context_preview = context_branch.invoke(question)
print("\n=== CONTEXT PREVIEW ===")
print(context_preview)

answer = chain.invoke(question)

print("\n=== ANSWER ===")
print(answer)
