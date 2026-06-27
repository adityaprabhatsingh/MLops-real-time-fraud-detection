# 1. Start with a lightweight, official Python image
FROM python:3.11-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Copy only the requirements file first (this leverages Docker caching)
COPY requirements.txt .

# 4. Install the Python dependencies inside the container
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy your application code and the saved model into the container
COPY app.py .
COPY model.pkl .

# 6. Expose the port the app runs on
EXPOSE 8000

# 7. Command to run the API when the container starts
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]