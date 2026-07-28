import os
import sys
import uvicorn
from pathlib import Path
from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi
from google.adk.cli.fast_api import get_fast_api_app
from dotenv import load_dotenv
from multi_tool_agent.agent import (
    list_available_documents,
    read_document_pages,
    index_documents,
    search_documents,
)

# Load environment variables from .env file if present
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

# Path config
AGENT_DIR = BASE_DIR  # Parent directory containing multi_tool_agent
# Set up DB path for sessions (use posix path to avoid Windows backslash issues)
SESSION_DB_PATH = Path(BASE_DIR) / "sessions.db"
SESSION_DB_URL = f"sqlite:///{SESSION_DB_PATH.as_posix()}"

# Create the FastAPI app using ADK's helper
app: FastAPI = get_fast_api_app(
    agents_dir=AGENT_DIR,
    session_service_uri=SESSION_DB_URL,
    allow_origins=["*"],  # In production, restrict this
    web=True,  # Enable the ADK Web UI
)



# Add custom endpoints
@app.get("/health")
async def health_check():
    return {"status": "healthy"}


@app.get("/agent-info")
async def agent_info():
    """Provide agent information"""
    try:
        from multi_tool_agent import root_agent
    except Exception as e:
        return {"error": "failed to import root_agent", "details": str(e)}

    tools = [getattr(t, "__name__", type(t).__name__) for t in getattr(root_agent, "tools", [])]
    return {
        "agent_name": getattr(root_agent, "name", None),
        "description": getattr(root_agent, "description", None),
        "model": getattr(root_agent, "model", None),
        "tools": tools,
    }


@app.get("/documents")
async def api_list_documents():
    return list_available_documents()


@app.get("/documents/{filename}")
async def api_read_document(filename: str, page_number: int = 1):
    return read_document_pages(filename=filename, page_number=page_number)


@app.post("/documents/index")
async def api_index_documents():
    return index_documents()


@app.get("/documents/search")
async def api_search_documents(query: str, n_results: int = 5):
    return search_documents(query=query, n_results=n_results)


if __name__ == "__main__":
    print("Starting FastAPI server...")
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=9999,
        reload=False,
    )
