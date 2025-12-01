import os
import uuid
import tempfile
import requests
from pathlib import Path

import typer
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores.pgvector import PGVector
from langchain_community.embeddings.groq import GroqEmbeddings
from langchain_community.chat_message_histories import PostgresChatMessageHistory
from langchain.chains import ConversationalRetrievalChain
from langchain.chat_models import ChatOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter

load_dotenv()

# Environment and database configuration
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
DB_URL = "postgresql+psycopg://ai:ai@localhost:5532/ai"
RUN_ID_FILE = Path("run_id.txt")

# Knowledge base setup
PDF_URL = "https://phi-public.s3.amazonaws.com/recipes/ThaiRecipes.pdf"

def download_pdf(url: str) -> str:
    response = requests.get(url)
    response.raise_for_status()
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    tmp_file.write(response.content)
    tmp_file.close()
    return tmp_file.name

def load_and_index_pdf(pdf_path: str, collection_name: str = "recipes"):
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs_split = splitter.split_documents(documents)

    embeddings = GroqEmbeddings()
    vectorstore = PGVector(
        embedding=embeddings,
        collection_name=collection_name,
        connection_string=DB_URL,
    )
    vectorstore.add_documents(docs_split)
    return vectorstore

# Load or create vector store
if not Path("vectorstore_initialized.txt").exists():
    pdf_path = download_pdf(PDF_URL)
    vectorstore = load_and_index_pdf(pdf_path)
    Path("vectorstore_initialized.txt").touch()
else:
    # Assume vectorstore already exists in DB
    embeddings = GroqEmbeddings()
    vectorstore = PGVector(
        embedding=embeddings,
        collection_name="recipes",
        connection_string=DB_URL,
    )

def pdf_assistant(new: bool = False, user: str = "user"):
    # Determine run ID
    if not new and RUN_ID_FILE.exists():
        run_id = RUN_ID_FILE.read_text().strip()
    else:
        run_id = str(uuid.uuid4())
        RUN_ID_FILE.write_text(run_id)

    # Setup memory for conversation
    memory = PostgresChatMessageHistory(
        session_id=run_id,
        connection_string=DB_URL,
    )

    # Setup LLM and chain
    llm = ChatOpenAI(temperature=0, model="gpt-4o-mini")
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(),
        memory=memory,
        return_source_documents=True,
    )

    print(f"Run ID: {run_id}\nType 'exit' or 'quit' to end the session.\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() in {"exit", "quit"}:
            print("Session ended.")
            break
        if not user_input.strip():
            continue
        response = chain({"question": user_input})
        answer = response.get("answer", "")
        print(f"Assistant: {answer}\n")

if __name__ == "__main__":
    typer.run(pdf_assistant)