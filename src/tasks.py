from src.celery_app import celery_app
from src.pipeline import PlaylistIndexer, settings_from_env
from src.vectordb.vector_store import VectorStoreError, initialize_vector_store


@celery_app.task(bind=True, name="playlist_rag.index_playlist")
def index_playlist(self, playlist_id: str, retry_failed: bool = False) -> dict:
    indexer = PlaylistIndexer(settings_from_env())
    indexer.start()
    meta = indexer.get(playlist_id)
    if meta["status"] != "queued" and not (
        meta["status"] == "running" and meta.get("task_id") == self.request.id
    ):
        return {"playlist_id": playlist_id, "status": meta["status"]}
    try:
        initialize_vector_store(indexer.s.database_url)
    except VectorStoreError as exc:
        indexer._set(
            playlist_id,
            status="failed",
            stage="failed",
            error=str(exc),
            message=str(exc),
        )
        return {"playlist_id": playlist_id, "status": "failed"}
    indexer.run_job(playlist_id, retry_failed=retry_failed, task_id=self.request.id)
    return {"playlist_id": playlist_id, "status": indexer.get(playlist_id)["status"]}
