"""Local runner mirroring virtual_insurance_agent.ipynb (RAG + Azure OpenAI chat)."""
from __future__ import annotations

import os

# Chroma reads this via pydantic Settings; must be set before chromadb is imported.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
PDF_DIR = PROJECT_ROOT / "Insurance Exam Documents"


def ensure_sample_pdfs() -> None:
    if not any(PDF_DIR.glob("*.pdf")):
        PDF_DIR.mkdir(parents=True, exist_ok=True)
        script = PROJECT_ROOT / "scripts" / "create_sample_kb.py"
        subprocess.run([sys.executable, str(script)], check=True)


def _azure_llm_configured() -> bool:
    return all(
        os.environ.get(k, "").strip()
        for k in (
            "AZURE_OPENAI_API_KEY",
            "AZURE_OPENAI_ENDPOINT",
            "AZURE_OPENAI_CHAT_DEPLOYMENT",
            "OPENAI_API_VERSION",
        )
    )


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")

    ensure_sample_pdfs()

    from langchain.chains import RetrievalQA
    from langchain.prompts import PromptTemplate
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain_community.document_loaders import PyPDFDirectoryLoader
    from langchain_community.embeddings.sentence_transformer import (
        SentenceTransformerEmbeddings,
    )
    from langchain_community.vectorstores import Chroma
    from langchain_openai import AzureChatOpenAI

    loader = PyPDFDirectoryLoader(str(PDF_DIR))
    docs = loader.load()
    print(f"Loaded {len(docs)} PDF pages from {PDF_DIR}")

    def split_docs(documents, chunk_size=500, chunk_overlap=100):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        return splitter.split_documents(documents)

    pages = split_docs(docs)
    print(f"Split into {len(pages)} chunks")

    embedding_function = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    db = Chroma.from_documents(pages, embedding_function)

    q = "what is risk management?"
    # Chroma returns distance here, not a 0-1 relevance score (avoids LangChain warnings).
    hits = db.similarity_search_with_score(q, k=2)
    print("\n--- Sample retrieval (risk management) ---")
    for doc, dist in hits:
        preview = doc.page_content[:280].replace("\n", " ")
        print(f"distance={dist:.3f} :: {preview}...")

    if not _azure_llm_configured():
        print(
            "\nAzure OpenAI is not fully configured. Set these in .env:\n"
            "  AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_CHAT_DEPLOYMENT, OPENAI_API_VERSION\n"
            "See: https://learn.microsoft.com/azure/ai-services/openai/chatgpt-quickstart\n"
            "Retrieval-only demo completed successfully."
        )
        return

    deployment = os.environ["AZURE_OPENAI_CHAT_DEPLOYMENT"].strip()
    api_version = os.environ["OPENAI_API_VERSION"].strip()

    llm = AzureChatOpenAI(
        azure_deployment=deployment,
        api_version=api_version,
        temperature=0.1,
        max_tokens=256,
    )
    retriever = db.as_retriever(similarity_score_threshold=0.6)
    prompt_template = """
You are a helpful insurance agent. Answer insurance related question using the given context.
Context: {context}
User Question: {question}
Answer in less than 100 words.
If you don't have any context and are unsure of the answer, reply that you don't know about this topic.
"""
    prompt = PromptTemplate(
        template=prompt_template.strip(),
        input_variables=["context", "question"],
    )
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        input_key="query",
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
        verbose=True,
    )
    query = "what is indemnity?"
    print(f"\n--- RAG answer (Azure deployment={deployment}) ---")
    response = chain({"query": query})
    print(response["result"])


if __name__ == "__main__":
    main()
