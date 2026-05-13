# FastAPI Backend Server
---

## Setup

### 1. Environment Requirements
- Python **3.9+**
- pip (Python Package Installer)

---

### 2. Create a Virtual Environment
- python -m venv .venv
- Activate the virtual environment:
  - Windows (PowerShell): .venv\Scripts\activate
  - Linux / macOS: source .venv/bin/activate
---
### 3. Install Dependencies
- pip install -r requirements.txt
- pip install "fastapi[standard]"
---
### 4. Run the Backend Server
- uvicorn app.main:app --reload
  - The --reload option enables automatic server reload during development.
---
### 5. Access the API
- Base URL: http://127.0.0.1:8000
- Swagger UI (API Documentation): http://127.0.0.1:8000/docs
