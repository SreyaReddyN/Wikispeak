# WikiSpeak++ 🎙️
### A Voice-Based Wikipedia Q&A System Using RAG

**CSCI 5253 — Data Center Scale Computing**  
Sreya Reddy (111344391) | Sai Aravind (111813276)

---

## What is WikiSpeak++?

WikiSpeak++ lets you point at any Wikipedia article, ask a question in plain English, and get a spoken audio answer back. No reading required.

The system uses **Retrieval Augmented Generation (RAG)** to find only the relevant parts of the article, feeds them to a BART transformer model to generate a summary, and converts the result to an MP3 audio file using gTTS.

---

## System Architecture

```
User → Rate Limiter → FastAPI → Cache Check
                                    ↓ (miss)
                              Redis Queue
                                    ↓
                           Celery Worker
                          ↙             ↘
               Path A (Truncate)    Path B (RAG)
               BART + gTTS          Chunk→Embed→FAISS→BART→gTTS
                          ↓             ↓
                    Google Cloud Storage (MP3s)
                    Google Cloud SQL (results)
```

---

## Requirements

### System Dependencies
```bash
sudo apt install -y python3-pip redis-server ffmpeg git
```

### Python Dependencies
```bash
pip3 install -r requirements.txt
```

### Key Python Packages
- `fastapi` — REST API
- `celery` — Background task queue
- `redis` — Message broker and cache
- `sentence-transformers` — MiniLM embedding model
- `faiss-cpu` — Vector similarity search
- `transformers` + `torch` — BART summarization model
- `gTTS` — Text to speech
- `streamlit` — Web frontend
- `rouge-score` — Summary quality evaluation
- `slowapi` — Rate limiting

---

## Project Structure

```
Wikispeak/
├── api/
│   └── main.py          # FastAPI app — endpoints, cache, rate limiter
├── pipeline/
│   ├── fetcher.py        # Wikipedia article fetcher
│   ├── chunker.py        # Text chunker (5-sentence overlapping chunks)
│   ├── embedder.py       # MiniLM embedding model
│   ├── vector_store.py   # FAISS vector search
│   └── summariser.py     # BART summarization
├── workers/
│   └── tasks_full.py     # Celery task — runs Path A and Path B
├── db/
│   └── models.py         # SQLAlchemy database models
├── eval/
│   └── rouge_eval.py     # ROUGE score evaluation
├── cache/
│   └── cache.py          # Redis exact cache logic
├── app.py                # Streamlit frontend
├── config.py             # Configuration (Redis URL, DB URL, etc.)
├── requirements.txt      # Python dependencies
└── README.md
```

---

## Cloud Services Setup

These three cloud services need to be configured before running the project on GCP.

### 1. Redis Cloud (Message Broker + Cache)

1. Go to [redis.com/try-free](https://redis.com/try-free) and create a free account
2. Create a new database — choose the free tier (30MB is enough)
3. Once created, click on the database and copy the **Public Endpoint** and **Password**
4. Your Redis URL will look like:
   ```
   redis://:YOUR_PASSWORD@YOUR_ENDPOINT:PORT
   ```
5. Add it to your `config.py`:
   ```python
   REDIS_URL = "redis://:YOUR_PASSWORD@YOUR_ENDPOINT:PORT"
   ```

Redis handles three jobs simultaneously:
- Celery job queue broker — holds pending jobs between the API and workers
- Exact result cache — returns repeat queries in 0.0s
- Rate limiter — tracks requests per IP

---

### 2. Google Cloud SQL (PostgreSQL Database)

1. Go to GCP Console → **Cloud SQL** → Create Instance
2. Choose **PostgreSQL** → PostgreSQL 14
3. Instance ID: `wikispeak-db`
4. Set a root password and note it down
5. Region: same as your VM (e.g., `us-central1`)
6. Machine type: Shared core is enough for this project
7. Click **Create Instance** — takes about 5 minutes
8. Once running, go to the instance → **Databases** → Create a database named `wikispeak`
9. Go to **Users** → Add a user (e.g., `wikispeak_user`) with a password
10. Go to **Connections** → Add your VM's external IP to the authorized networks
11. Your database URL will look like:
    ```
    postgresql://wikispeak_user:PASSWORD@CLOUD_SQL_IP/wikispeak
    ```
12. Add it to your `config.py`:
    ```python
    DATABASE_URL = "postgresql://wikispeak_user:PASSWORD@CLOUD_SQL_IP/wikispeak"
    ```
13. Install the PostgreSQL driver on your VM:
    ```bash
    pip3 install psycopg2-binary --break-system-packages
    ```
14. Initialize the database tables:
    ```bash
    python3 -c "from db.models import Base, engine; Base.metadata.create_all(engine); print('Database ready')"
    ```

---

### 3. Google Cloud Storage (Audio File Storage)

1. Go to GCP Console → **Cloud Storage** → Create Bucket
2. Bucket name: `wikispeak-audio` (must be globally unique — add your initials if taken)
3. Region: same as your VM (e.g., `us-central1`)
4. Access control: **Fine-grained**
5. Click **Create**
6. Go to the bucket → **Permissions** → Add `allUsers` with role `Storage Object Viewer` so audio files are publicly accessible
7. Install the GCS Python library on your VM:
    ```bash
    pip3 install google-cloud-storage --break-system-packages
    ```
8. Authenticate on your VM:
    ```bash
    gcloud auth application-default login
    ```
9. Add your bucket name to `config.py`:
    ```python
    GCS_BUCKET_NAME = "wikispeak-audio"
    ```

Audio files (200–400 KB each) are uploaded to GCS and a public URL is returned with each job result.

---

### config.py Example

After setting up all three services, your `config.py` should look like this:

```python
# Redis Cloud
REDIS_URL = "redis://:YOUR_PASSWORD@YOUR_ENDPOINT:PORT"

# Google Cloud SQL
DATABASE_URL = "postgresql://wikispeak_user:PASSWORD@CLOUD_SQL_IP/wikispeak"

# Google Cloud Storage
GCS_BUCKET_NAME = "wikispeak-audio"
```

---

## How to Run Locally

### 1. Clone the repo
```bash
git clone https://github.com/SreyaReddyN/wikispeak-plus-plus.git
cd wikispeak-plus-plus
```

### 2. Install dependencies
```bash
pip3 install -r requirements.txt
```

### 3. Start Redis
```bash
# Mac
brew services start redis

# Linux
sudo systemctl start redis-server
```

### 4. Initialize the database
```bash
python3 -c "from db.models import Base, engine; Base.metadata.create_all(engine); print('Database ready')"
```

### 5. Start the Celery worker (Terminal 1)
```bash
# Mac (Apple Silicon — must use solo pool)
celery -A workers.tasks_full worker --loglevel=info --pool=solo

# Linux (full concurrency)
celery -A workers.tasks_full worker --loglevel=info --concurrency=2
```

### 6. Start the FastAPI server (Terminal 2)
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### 7. Start the Streamlit UI (Terminal 3)
```bash
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

### 8. Open the UI
```
http://localhost:8501
```

---

## How to Run on GCP

### 1. SSH into your VM
From GCP Console → Compute Engine → VM instances → SSH

### 2. Install system dependencies
```bash
sudo apt update && sudo apt install -y python3-pip redis-server ffmpeg git
sudo systemctl enable redis-server && sudo systemctl start redis-server
```

### 3. Clone the repo and install packages
```bash
git clone https://github.com/SreyaReddyN/wikispeak-plus-plus.git
cd wikispeak-plus-plus
pip3 install -r requirements.txt
echo 'export PATH=$PATH:/home/$USER/.local/bin' >> ~/.bashrc && source ~/.bashrc
```

### 4. Initialize the database
```bash
python3 -c "from db.models import Base, engine; Base.metadata.create_all(engine); print('Database ready')"
```

### 5. Open firewall ports in GCP
In GCP Console → VPC Network → Firewall → Create Firewall Rule for:
- Port `8000` (FastAPI)
- Port `8501` (Streamlit)
- Port `5555` (Flower dashboard)

### 6. Start all services (one per SSH terminal)

**Terminal 1 — Celery worker:**
```bash
cd ~/wikispeak-plus-plus && celery -A workers.tasks_full worker --loglevel=info --concurrency=2
```

**Terminal 2 — FastAPI:**
```bash
cd ~/wikispeak-plus-plus && uvicorn api.main:app --host 0.0.0.0 --port 8000
```

**Terminal 3 — Streamlit:**
```bash
cd ~/wikispeak-plus-plus && streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

**Terminal 4 — Flower (optional monitoring):**
```bash
cd ~/wikispeak-plus-plus && celery -A workers.tasks_full flower --port=5555
```

---

## API Usage

### Submit a job
```bash
curl -X POST http://localhost:8000/summarize \
  -H "Content-Type: application/json" \
  -d '{"url": "https://en.wikipedia.org/wiki/Black_hole", "question": "How do black holes form?", "mode": "rag"}'
```

**Modes:**
- `rag` — Path B only (RAG, recommended)
- `both` — Runs Path A (truncate) and Path B (RAG) and compares them

**Response:**
```json
{"job_id": "abc123", "status": "pending", "message": "Job queued."}
```

### Poll for results
```bash
curl http://localhost:8000/jobs/abc123
```

### Get ROUGE evaluation scores
```bash
curl http://localhost:8000/eval/abc123
```

### Check API health
```bash
curl http://localhost:8000/health
```

---

## Monitoring

Open Flower dashboard in your browser:
```
http://YOUR_VM_IP:5555
```

Shows live worker status, active tasks, task history, and load average.

---

## Cloud Services Used

| Service | Purpose |
|---|---|
| Redis Cloud | Job queue broker, result cache, rate limiter |
| Google Cloud SQL (PostgreSQL) | Job storage and history |
| Google Cloud Storage | MP3 audio file storage |
| GCP VM (e2-medium, Ubuntu 22.04) | Hosts API, workers, and frontend |

---

## Testing

### Test individual pipeline modules
```bash
python3 pipeline/fetcher.py          # Fetches Alan Turing article
python3 pipeline/vector_store.py     # Builds RAG pipeline and retrieves chunks
```

### Test relevance guard
Send an off-topic question — the system should respond with "I don't know":
```bash
curl -X POST http://localhost:8000/summarize \
  -H "Content-Type: application/json" \
  -d '{"url": "https://en.wikipedia.org/wiki/Alan_Turing", "question": "How do I make chocolate cake?", "mode": "rag"}'
```

### Test cache
Submit the same question twice — the second response should return instantly with `0.0s` latency.

---

## Known Limitations

- BART runs on CPU — fresh queries take 20–40 seconds
- Semantic cache (tier 2, similarity > 0.92) not yet implemented
- Services must be manually restarted if the VM reboots
- Cloud Run containerisation not yet configured

---

## Live Demo

- **Streamlit UI:** `http://136.112.72.123:8501`
- **API Docs:** `http://136.112.72.123:8000/docs`
- **Flower Dashboard:** `http://136.112.72.123:5555`
