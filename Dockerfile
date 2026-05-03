FROM python:3.12-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY model/ ./model/
COPY app/ ./app/

# Pre-train the model at build time so startup is instant
RUN python -c "
import sys; sys.path.insert(0,'.')
from model.classifier import DocumentClassifier
dc = DocumentClassifier()
print('Model trained and saved.')
"

EXPOSE 8080

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
