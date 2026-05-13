import os
import shutil
import logging
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

logging.getLogger("pypdf").setLevel(logging.ERROR)
load_dotenv()

PERSIST_DIR = "./chroma_db"
PDF_PATH = "sample.pdf"
REBUILD = os.environ.get("REBUILD", "0") == "1"

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

if REBUILD and os.path.isdir(PERSIST_DIR):
    print("REBUILD=1 -> clearing existing chroma_db ...")
    shutil.rmtree(PERSIST_DIR)

# Build the index only if missing; otherwise reuse it
if not os.path.isdir(PERSIST_DIR) or not os.listdir(PERSIST_DIR):
    print("Building vector index (one-time)...")
    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()
    print(f"Loaded {len(documents)} pages")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    docs = splitter.split_documents(documents)
    print(f"Created {len(docs)} chunks")

    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embedding,
        persist_directory=PERSIST_DIR,
    )
else:
    print("Loading existing vector index ...")
    vectorstore = Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embedding,
    )

retriever = vectorstore.as_retriever(search_kwargs={"k": 8})
llm = ChatGroq(model="llama-3.1-8b-instant")

print("\nReady. Type your question (or 'exit').")
while True:
    query = input("\nAsk your PDF: ").strip()
    if not query or query.lower() in {"exit", "quit"}:
        break

    retrieved_docs = retriever.invoke(query)

    print("\nTop Chunks Retrieved:")
    for i, doc in enumerate(retrieved_docs, 1):
        page = doc.metadata.get("page", "?")
        print(f"\n--- Chunk {i} (page {page}) ---")
        print(doc.page_content[:400])

    context = "\n\n".join(d.page_content for d in retrieved_docs)
    prompt = f"""You are a helpful assistant answering questions about a book.
Use ONLY the context below. If the answer is not in the context, say so.

Context:
{context}

Question: {query}
Answer:"""

    response = llm.invoke(prompt)
    print("\nFINAL ANSWER:\n")
    print(response.content)
