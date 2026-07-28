import time
import datetime
import requests
import glob
import os
from zoneinfo import ZoneInfo
from google.adk.agents import Agent
from pypdf import PdfReader
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(__file__)
print(f"Base directory for documents: {BASE_DIR}")
PDF_FOLDER = os.path.join(BASE_DIR, "documents")  # Ensure this folder exists and contains PDF files
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
COLLECTION_NAME = "pdf_docs"
_embedding_model = None


def get_chroma_client():
    os.makedirs(CHROMA_DIR, exist_ok=True)
    # Use the new persistent Settings configuration instead of the
    # deprecated `chroma_db_impl` option. This sets up an on-disk
    # persistent Chroma client using the default Rust bindings API.
    settings = Settings(
        is_persistent=True,
        persist_directory=CHROMA_DIR,
    )
    return chromadb.Client(settings)


def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model

def list_available_documents() -> dict:
    """Lists the titles of all available PDF documents in the local repository."""
    os.makedirs(PDF_FOLDER, exist_ok=True)
    files = glob.glob(os.path.join(PDF_FOLDER, "*.pdf"))
    
    if not files:
        return {"status": "success", "documents": [], "message": "No documents found in the folder."}
        
    doc_names = [os.path.basename(f) for f in files]
    return {"status": "success", "documents": doc_names}

def read_document_pages(filename: str, page_number: int = 1) -> dict:
    """
    Reads and parses a specific page from a chosen PDF document to view its content.
    Args:
        filename (str): The exact filename of the PDF (e.g., 'contract.pdf').
        page_number (int): The specific page number to view (starts at 1).
    """
    file_path = os.path.join(PDF_FOLDER, filename)
    
    if not os.path.exists(file_path):
        return {"status": "error", "message": f"File '{filename}' not found in local directory."}
        
    try:
        reader = PdfReader(file_path)
        total_pages = len(reader.pages)
        
        if page_number < 1 or page_number > total_pages:
            return {
                "status": "error", 
                "message": f"Invalid page. Document has {total_pages} total pages."
            }
            
        # Extract text from the requested page (0-indexed in pypdf)
        page_text = reader.pages[page_number - 1].extract_text()
        
        return {
            "status": "success",
            "filename": filename,
            "current_page": page_number,
            "total_pages": total_pages,
            "content": page_text.strip() if page_text else "[No extractable text found on this page]"
        }
    except Exception as e:
        return {"status": "error", "message": f"Failed to parse PDF: {str(e)}"}


def get_weather(city: str) -> dict:
    """Get the current live weather in a city."""
    try:
        time.sleep(2)  # Pacing buffer
        # 1. Look up coordinates for the city name
        geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1"
        geo_res = requests.get(geo_url).json()
        
        if not geo_res.get("results"):
            return {"status": "error", "message": f"City '{city}' not found."}
            
        location = geo_res["results"][0]
        lat, lon = location["latitude"], location["longitude"]
        
        # 2. Fetch the live weather data
        weather_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true"
        weather_res = requests.get(weather_url).json()
        current = weather_res["current_weather"]
        
        return {
            "status": "success",
            "report": f"The weather in {location['name']} is currently {current['temperature']}°C with a wind speed of {current['windspeed']} km/h."
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}   

def get_current_time(city: str) -> dict:
    """Get the current live time in any major city globally."""
    try:
        time.sleep(2)  # Pacing buffer  
        # 1. Ask the free geocoding endpoint for the IANA timezone identifier
        geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1"
        geo_res = requests.get(geo_url).json()
        
        if not geo_res.get("results"):
            return {"status": "error", "error_message": f"City '{city}' not found."}
            
        # 2. Extract the timezone (e.g., "Europe/Paris" or "Asia/Tokyo")
        timezone_name = geo_res["results"][0]["timezone"]
        
        # 3. Use your existing local python code to look up the time safely
        tz = ZoneInfo(timezone_name)
        now = datetime.datetime.now(tz)
        
        return {
            "status": "success",
            "report": f"The current time in {city} is {now.strftime('%Y-%m-%d %H:%M:%S %Z')}."
        }
    except Exception as e:
        return {"status": "error", "error_message": str(e)}


def index_documents() -> dict:
    """Index all PDF pages into a Chroma vector store."""
    try:
        client = get_chroma_client()
        collection = client.get_or_create_collection(name=COLLECTION_NAME)
        model = get_embedding_model()

        os.makedirs(PDF_FOLDER, exist_ok=True)
        files = glob.glob(os.path.join(PDF_FOLDER, "*.pdf"))
        if not files:
            return {"status": "error", "message": "No PDF files found to index."}

        ids = []
        metadatas = []
        documents = []

        for pdf_path in files:
            reader = PdfReader(pdf_path)
            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if not text.strip():
                    continue
                ids.append(f"{os.path.basename(pdf_path)}-page-{page_num}")
                metadatas.append({"filename": os.path.basename(pdf_path), "page": page_num})
                documents.append(text)

        if not documents:
            return {"status": "error", "message": "No extractable text found in PDFs."}

        embeddings = model.encode(documents).tolist()
        collection.add(
            ids=ids,
            metadatas=metadatas,
            documents=documents,
            embeddings=embeddings,
        )
        client.persist()

        return {"status": "success", "indexed_documents": len(documents)}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def search_documents(query: str, n_results: int = 5) -> dict:
    """Search the indexed documents using semantic similarity."""
    try:
        client = get_chroma_client()
        collection = client.get_collection(name=COLLECTION_NAME)
        model = get_embedding_model()

        query_embedding = model.encode([query]).tolist()
        results = collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        return {"status": "success", "results": results}
    except Exception as e:
        return {"status": "error", "message": str(e)}

root_agent = Agent(
    name="weather_time_agent",
    model="gemini-flash-latest",  
    description="Agent that provides weather and time information for cities.",
    instruction="You help users with time and weather information for various cities.",
    tools=[get_weather, get_current_time, list_available_documents, read_document_pages, index_documents, search_documents],
)