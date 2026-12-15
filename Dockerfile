FROM python:3.11-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY cxr ./cxr
COPY app ./app
COPY runs/resnet18/model.pt ./runs/resnet18/model.pt
ENV MODEL_PATH=/srv/runs/resnet18/model.pt
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
