

\# AI Customer Support \& Complaint Resolution System



\## Project Overview



An AI-powered customer support application built using Retrieval-Augmented Generation (RAG).



The system retrieves company policies and uses a local LLM to analyze customer complaints and generate responses.



\## Features



\- RAG-based company FAQ retrieval

\- AI complaint classification

\- Priority detection (High, Medium, Low)

\- Sentiment analysis

\- Automatic Complaint ID generation

\- SQLite complaint database

\- Complaint History Dashboard

\- Search and filtering

\- CSV report export



\## Technologies Used



\- Python

\- Streamlit

\- LangChain

\- ChromaDB

\- Hugging Face Embeddings

\- Ollama (Llama 3.2)

\- SQLite



\## Project Structure



AI\_Customer\_Support\_RAG/

\- app/

&#x20; - main.py

\- data/

&#x20; - company\_faq.txt

\- vector\_db/

\- complaints.db

\- ingest.py

\- database.py

\- requirements.txt



\## How to Run



1\. Install Python 3.12.

2\. Install Ollama.

3\. Download the model:



&#x20;  ollama pull llama3.2



4\. Install dependencies:



&#x20;  pip install -r requirements.txt



5\. Create the vector database:



&#x20;  python ingest.py



6\. Create the complaint database:



&#x20;  python database.py



7\. Start the application:



&#x20;  streamlit run app/main.py



\## Author



Mechanical Engineer | Python | Machine Learning | Generative AI



