# FreshSense Setup Guide

Follow these steps to set up the FreshSense AI Food Freshness Detection system.

## 1. Backend Setup (Flask)

### Prerequisites
- Python 3.8+
- pip

### Steps
1. Navigate to the `backend` directory:
   ```bash
   cd backend
   ```
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. (Optional) Train the model:
   - Prepare your dataset in a folder (e.g., `data/`) with subfolders: `Fresh`, `Medium`, `Rotten`.
   - Run the training script:
     ```bash
     python train.py --data_dir ./data
     ```
5. Run the Flask API:
   ```bash
   python app.py
   ```
   The API will be available at `http://127.0.0.1:5001`.

---

## 2. Frontend Setup (Streamlit)

### Prerequisites
- Streamlit installed (`pip install streamlit`)

### Steps
1. (If not already done) Install dependencies:
   ```bash
   pip install streamlit requests
   ```
2. Run the Streamlit app:
   ```bash
   streamlit run frontend_streamlit/app.py
   ```
   The web interface will typically open at `http://localhost:8501`.

---

## 3. Configuration
- The Streamlit app is configured to connect to the backend at `http://127.0.0.1:5001`.
- If your backend is hosted on a different IP, update the `API_URL` variable at the top of `frontend_streamlit/app.py`.
