from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
import os

DOC_PATH = os.path.join(os.getcwd(), "docs")
DB_PATH  = os.path.join(os.getcwd(), "vectorstore")

loader = DirectoryLoader(
    DOC_PATH,
    glob="**/*.txt",
    loader_cls=TextLoader
)
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(docs)

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

db = FAISS.from_documents(
    chunks,
    embeddings
)

db.save_local(DB_PATH)

print("Vector DB created")