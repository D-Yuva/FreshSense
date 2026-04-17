# FreshSense Deployment Guide

This guide provides instructions on how to deploy the FreshSense system to a production-ready environment.

## 1. Backend Deployment (Flask)

### Using Docker
1. Create a `Dockerfile` in the `backend` directory:
   ```dockerfile
   FROM python:3.9-slim
   WORKDIR /app
   COPY requirements.txt .
   RUN pip install -r requirements.txt
   COPY . .
   CMD ["gunicon", "--bind", "0.0.0.0:5000", "app:app"]
   ```
2. Build and run the container:
   ```bash
   docker build -t fresh-sense-backend .
   docker run -p 5000:5000 fresh-sense-backend
   ```

### Recommended Hosting Services
- **Render.com**: Easy integration with GitHub, supports Python/Flask.
- **Heroku**: Standard platform for Flask applications.
- **PythonAnywhere**: Simple and specialized for Python hosting.

---

## 2. Frontend Deployment (Streamlit)

### Using Streamlit Cloud
1. Push your code to a GitHub repository.
2. Sign in to [Streamlit Cloud](https://share.streamlit.io/).
3. Connect your repository and deploy the `frontend_streamlit/app.py` file.

### Containerizing the Frontend
1. Create a `Dockerfile` in `frontend_streamlit/`:
   ```dockerfile
   FROM python:3.9-slim
   WORKDIR /app
   COPY requirements.txt .
   RUN pip install streamlit requests
   COPY . .
   EXPOSE 8501
   CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
   ```
2. Build and run:
   ```bash
   docker build -t fresh-sense-frontend .
   docker run -p 8501:8501 fresh-sense-frontend
   ```

---

## 3. Important Considerations
- **Environment Variables**: Use environment variables for API base URLs in production.
- **Security**: Ensure the backend uses HTTPS in production.
- **Performance**: MobileNetV2 is optimized for mobile, but for heavy traffic, consider using a queue (e.g., Celery) for inference.
