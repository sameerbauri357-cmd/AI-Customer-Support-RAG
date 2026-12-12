
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

print("Starting document ingestion...")

# Step 1: Load customer FAQ document
loader = TextLoader(
    "data/company_faq.txt",
    encoding="utf-8"
)

documents = loader.load()

print("Document loaded successfully!")

# Step 2: Split document into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

print("Total chunks created:", len(chunks))

# Step 3: Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded successfully!")

# Step 4: Create vector database
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="vector_db",
    collection_name="customer_support"
)

print("Documents stored in ChromaDB!")

print("RAG knowledge base created successfully!")
