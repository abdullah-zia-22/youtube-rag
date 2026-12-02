# YouTube Playlist RAG

Ask questions about a YouTube playlist and get answers grounded in its captions, with citations and links to the relevant video moments. The web app downloads captions, stores embeddings in PostgreSQL with [pgvector](https://github.com/pgvector/pgvector), and runs its language and embedding models locally through [Ollama](https://ollama.com/).

## Features

- Index a YouTube playlist in the background and track progress.
- Search captions and stream answers with cited transcript excerpts.
- Open a source at its timestamp or play it in the app.
- Resume interrupted indexing, retry failed caption downloads, update an index, or delete it.
- Keep playlist data and model inference on your machine.

## Requirements

- Python 3.10 or newer.
- PostgreSQL with the `vector` extension installed.
- Redis, used by Celery to queue indexing jobs.
- A running Celery worker.
- [Ollama](https://ollama.com/download) installed and running.
- Enough memory for the Ollama models you choose.
- A public or otherwise accessible YouTube playlist. Videos need captions in one of the configured languages to be indexed.

## Docker and host setup

Docker Compose runs the API, Celery worker, Redis, and PostgreSQL/pgvector. Ollama and its models run on the host machine. The API and worker share `./data` so they can access the same playlist transcripts and status files.

1. Install [Ollama](https://ollama.com/download) on your computer, start it, and download the models:

   ```bash
   ollama pull bge-m3
   ollama pull llama3.2
   ```

2. Start the API, Celery worker, Redis, and PostgreSQL:

   ```bash
   docker compose up --build -d --remove-orphans
   ```

   The worker starts automatically with the other services, uses the Compose network for Redis and PostgreSQL, and connects to host Ollama through `host.docker.internal`.

3. Open <http://localhost:8000>. The health banner will clear when Ollama, PostgreSQL, Redis, and the Celery worker are available.

Useful Docker commands:

```bash
docker compose ps
docker compose logs -f api
docker compose logs -f worker
docker compose down
```

PostgreSQL is available to desktop clients such as pgAdmin at `127.0.0.1:5433` (database `youtube_rag`, user/password `postgres`/`postgres`). Redis is available at `127.0.0.1:6379`.

`docker compose down` preserves database and playlist data. `docker compose down -v` removes the PostgreSQL and Redis data volumes; playlist files under `./data` are separate and remain on the host.

The app and worker create their tables and enable the `vector` extension; the PostgreSQL user must have permission to create that extension. The API and worker use the Compose service addresses for PostgreSQL and Redis and share the mounted `data/playlists` directory. `.env` can override model and pipeline settings; it is excluded from Git, so commit configuration changes to `.env.example`, never secrets to `.env`.

The default embedding model is `bge-m3`; the default answer model is `llama3.2`. Both must be installed in the host's Ollama instance.

## Use

1. Paste a YouTube playlist URL in the sidebar. Optionally set a maximum number of videos for a smaller test index.
2. Select the playlist and wait for indexing to finish. Videos without usable captions are reported and skipped.
3. Ask a question. Answers use the indexed captions, show citations, and link to source timestamps.
4. Use **Update** to check for playlist changes. **Resume** continues a stopped or interrupted job; **Retry videos without captions** retries permanent caption failures.

Indexing runs one playlist at a time. Existing transcripts and embeddings are kept between runs, so work can resume after interruption.

## Indexing stages

The worker pipeline is split into explicit steps:

1. Fetch and save each video's captions.
2. Clean caption text, remove repeated auto-caption phrases, and chunk by word count while preserving timestamps (`clean_segments` and `build_chunks` in `src/chunking/chunker.py`).
3. Embed chunk text with Ollama. Reusable embeddings are cached in PostgreSQL's `embedding_cache`.
4. Save chunk metadata and vectors to `playlist_chunks`, with model and build information in `playlist_indexes`.
5. Search using pgvector cosine distance (`<=>`), then apply per-video and neighboring-chunk limits before answering.

`Manager` in `src/pipeline.py` handles playlist state and queues tasks; `PlaylistIndexer` performs the stages inside a Celery worker.

## Configuration

All settings are optional environment variables in docker compose:

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_MODEL` | `llama3.2` | Ollama chat model used to answer questions. |
| `EMBED_MODEL` | `bge-m3` | Ollama embedding model used to build and query indexes. Existing indexes must use the same model. |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server URL. |
| `NUM_CTX` | `4096` | Context window passed to the chat model. |
| `MAX_VIDEOS` | `300` | Maximum videos indexed per playlist. |
| `FETCH_DELAY` | `2.0` | Base delay between caption requests. |
| `RETRY_WAIT` | `5.0` | Base wait between retries for transient caption errors. |
| `DATA_DIR` | `data/playlists` | Directory where playlist data and indexes are stored. |
| `DATABASE_URL` | `postgresql://postgres:postgres@localhost:5433/youtube_rag` | PostgreSQL connection. Compose services use `postgres:5432` internally. |
| `CELERY_BROKER_URL` | `redis://localhost:6379/0` | Redis URL used to queue indexing jobs. Compose services use `redis:6379` internally. |
| `CELERY_RESULT_BACKEND` | `redis://localhost:6379/1` | Redis URL used for Celery task results. Compose services use `redis:6379` internally. |

The API and worker read override settings from `.env`. Both containers connect to host-installed Ollama through `host.docker.internal`. `MAX_VIDEOS` and model names can be changed in `.env`; recreate the API and worker containers after changing them. They share `data/playlists` so both see the same playlist state.

## API

The interactive API documentation is available at <http://127.0.0.1:8000/docs>.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Check Ollama, PostgreSQL, Redis, and the Celery worker. |
| `GET` | `/api/playlists` | List indexed and indexing playlists. |
| `POST` | `/api/playlists` | Queue a playlist. JSON: `{"url":"https://www.youtube.com/playlist?list=...","limit":10}`. |
| `GET` | `/api/playlists/{id}` | Get playlist status and video details. |
| `POST` | `/api/playlists/{id}/cancel` | Stop an active indexing job. |
| `POST` | `/api/playlists/{id}/resume` | Resume indexing; optional JSON `{"retry_failed":true}`. |
| `DELETE` | `/api/playlists/{id}` | Delete playlist data and its index. |
| `POST` | `/api/ask` | Ask a question; returns newline-delimited JSON events as a stream. |

The `/api/ask` request accepts `playlist_id`, `question`, and optional `top_k` (1–10, default 5) and `min_score` (0–1, default 0). The stream emits retrieval status, answer tokens, and a final event containing sources and answer statistics.

## Standalone transcript tools

The web app is the recommended way to index and query playlists. The repository also includes utilities for working with a separate single-project dataset under `data/`:

```bash
python src/ingestion/loader.py --playlist "https://www.youtube.com/playlist?list=PLAYLIST_ID" --limit 10
python src/chunking/chunker.py --sample 5
python src/embeddings/embedder.py --model bge-m3
```

These utilities write source files under `data/` and save their standalone vector index to the `standalone` playlist in pgvector. Web app playlists use their YouTube playlist ID as the pgvector key. Reusable embeddings are cached in PostgreSQL, not as NumPy files.

## Data and privacy

By default, each playlist's metadata, downloaded captions, and cleaned chunks are stored under `data/playlists/<playlist_id>/`. Its vector embeddings, searchable chunk metadata, and reusable embedding cache are stored in PostgreSQL. Existing per-playlist NumPy indexes are migrated to pgvector the first time that playlist is queried. Deleting a playlist removes its local files, pgvector index rows, and its embedding-cache rows.

Model inference is sent to the configured Ollama host. Playlist listing and caption retrieval require network access to YouTube. This app has no authentication; keep it bound to `127.0.0.1` and do not expose it directly to the internet.

## Troubleshooting

- **Service health warning:** check the listed services. For Ollama, start it and verify `OLLAMA_HOST`; pull the configured embedding and chat models. For Celery, confirm the worker is running and connected to Redis.
- **No captions were indexed:** the playlist may be private, unavailable, or lack captions in English. Failed videos appear in the playlist details.
- **YouTube blocks caption requests:** wait before resuming. Completed caption downloads are retained.
- **Slow or incomplete answers:** try fewer excerpts in the Advanced options, or increase `NUM_CTX` if your machine and model support it.
- **Port already in use:** change the host-side port mapping in `docker-compose.yml`, then restart the API service.

## Project layout

```text
youtube-rag/
├── README.md
├── requirements.txt
├── .env.example
├── config.yaml
├── main.py
├── src/
│   ├── api/routes.py
│   ├── celery_app.py
│   ├── tasks.py
│   ├── ingestion/loader.py
│   ├── chunking/chunker.py
│   ├── embeddings/embedder.py
│   ├── vectordb/vector_store.py
│   ├── retrieval/retriever.py
│   ├── prompt/prompt_templates.py
│   ├── llm/llm_client.py
│   ├── utils/helpers.py
│   └── pipeline.py
├── static/
├── tests/
├── logs/
└── data/playlists/
```
