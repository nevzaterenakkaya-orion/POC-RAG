from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM
from langchain_ollama import OllamaEmbeddings

DB_PATH = "vectorstore"

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

db = FAISS.load_local(
    DB_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = db.as_retriever(
    search_kwargs={"k": 5}
)

llm = OllamaLLM(
    model="phi3"
)


def ask(question: str):

    docs = retriever.invoke(question)

    context = "\n\n".join(
        [d.page_content for d in docs]
    )

    prompt = f"""
Use the context below to answer.

Context:
{context}

Question:
{question}

Answer:
"""

    answer = llm.invoke(prompt)

    return {
        "answer": answer,
        "context": [d.page_content for d in docs]
    }