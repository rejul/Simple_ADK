import time
import datetime
import requests
import glob
import os
from zoneinfo import ZoneInfo
from google.adk.agents import Agent
from pypdf import PdfReader

BASE_DIR = os.path.dirname(__file__)
print(f"Base directory for documents: {BASE_DIR}")
PDF_FOLDER = os.path.join(BASE_DIR, "documents")  # Ensure this folder exists and contains PDF files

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

root_agent = Agent(
    name="weather_time_agent",
    model="gemini-flash-latest",  
    description="Agent that provides weather and time information for cities.",
    instruction="You help users with time and weather information for various cities.",
    tools=[get_weather, get_current_time, list_available_documents, read_document_pages],
)