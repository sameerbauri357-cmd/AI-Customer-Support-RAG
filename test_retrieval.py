
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Connect to existing ChromaDB
vector_store = Chroma(
    persist_directory="vector_db",
    embedding_function=embeddings,
    collection_name="customer_support"
)

# Ask a question
question = "What is the warranty period?"

# Retrieve relevant documents
results = vector_store.similarity_search(
    question,
    k=2
)

# Display results
print("\nRetrieved Information:\n")

for document in results:
    print(document.page_content)
    print("--------------------")
