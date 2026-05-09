FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1
WORKDIR /experiment

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY AgentDays_10K_dataset.py evaluate_memory.py run_experiment.py ./

CMD ["python", "-u", "run_experiment.py"]
