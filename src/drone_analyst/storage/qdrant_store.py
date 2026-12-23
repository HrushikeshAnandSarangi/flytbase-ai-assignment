"""Qdrant vector + payload index for frame search, entity re-identification, and Critic context."""

from typing import Any
import uuid

from qdrant_client import QdrantClient, models

from drone_analyst.config import Settings
from drone_analyst.embeddings import EmbeddingService
from drone_analyst.schemas import FrameLogEntry


def _point_uuid(run_id: str, frame_index: int) -> str:
    """Create a deterministic UUID5 for idempotent Qdrant upserts per (run_id, frame_index)."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{run_id}:{frame_index}"))


class QdrantFrameIndex:
    """Hybrid semantic + payload-filtered frame store backed by Qdrant Cloud or :memory:."""

    def __init__(self, settings: Settings, embedder: EmbeddingService, client: QdrantClient | None = None):
        self.settings = settings
        self.embedder = embedder
        self.is_cloud = False
        self.storage_mode = "qdrant_memory_fallback"
        self.collection_name = f"{settings.qdrant_collection_prefix}_{self.embedder.dimension}"

        if client is not None:
            self.client = client
            self._ensure_collection()
            return

        if settings.qdrant_url:
            try:
                cloud_client = QdrantClient(
                    url=settings.qdrant_url,
                    api_key=settings.qdrant_api_key or None,
                    timeout=30.0,
                )
                self.client = cloud_client
                self.is_cloud = True
                self.storage_mode = "qdrant_cloud"
                self._ensure_collection()
                return
            except Exception:
                # Degraded mode: gracefully fall back to in-memory Qdrant
                self.is_cloud = False
                self.storage_mode = "qdrant_memory_fallback"

        self.client = QdrantClient(":memory:")
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.embedder.dimension,
                    distance=models.Distance.COSINE,
                ),
            )
            if self.is_cloud:
                for field_name, schema in [
                    ("run_id", models.PayloadSchemaType.KEYWORD),
                    ("zone", models.PayloadSchemaType.KEYWORD),
                    ("severity", models.PayloadSchemaType.KEYWORD),
                    ("object_labels", models.PayloadSchemaType.KEYWORD),
                    ("timestamp_sec", models.PayloadSchemaType.FLOAT),
                    ("frame_index", models.PayloadSchemaType.INTEGER),
                ]:
                    try:
                        self.client.create_payload_index(
                            collection_name=self.collection_name,
                            field_name=field_name,
                            field_schema=schema,
                        )
                    except Exception:
                        pass

    def upsert_frame(self, entry: FrameLogEntry) -> str:
        """Embed and upsert a frame record + telemetry/object payload into Qdrant."""
        object_labels = sorted({o.label.lower() for o in entry.objects if o.label})
        index_text = (
            f"zone {entry.zone} | time {entry.clock_time} | "
            f"{entry.caption} | {entry.activity} | "
            f"objects {' '.join(entry.entities or object_labels)}"
        )
        vector = self.embedder.embed_text(index_text)
        point_id = _point_uuid(entry.run_id, entry.frame_index)
        payload = {
            "run_id": entry.run_id,
            "frame_index": entry.frame_index,
            "timestamp_sec": entry.timestamp_sec,
            "clock_time": entry.clock_time,
            "zone": entry.zone,
            "latitude": entry.latitude,
            "longitude": entry.longitude,
            "altitude_m": entry.altitude_m,
            "gated_out": entry.gated_out,
            "caption": entry.caption,
            "activity": entry.activity,
            "object_labels": object_labels,
            "entities": entry.entities,
            "severity": entry.severity,
            "log_line": entry.log_line,
            "critic_status": entry.critic_status,
        }
        for attempt in range(3):
            try:
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=[models.PointStruct(id=point_id, vector=vector, payload=payload)],
                )
                break
            except Exception:
                if attempt == 2:
                    raise
        return point_id

    @staticmethod
    def _build_filter(
        run_id: str | None = None,
        zone: str | None = None,
        object_label: str | None = None,
        object_labels: list[str] | None = None,
        start_sec: float | None = None,
        end_sec: float | None = None,
        severity: str | None = None,
        max_frame_index: int | None = None,
    ) -> models.Filter | None:
        must: list[models.Condition] = []
        if run_id:
            must.append(models.FieldCondition(key="run_id", match=models.MatchValue(value=run_id)))
        if zone:
            must.append(models.FieldCondition(key="zone", match=models.MatchValue(value=zone)))
        if object_labels:
            must.append(
                models.FieldCondition(
                    key="object_labels",
                    match=models.MatchAny(any=[lbl.lower() for lbl in object_labels]),
                )
            )
        elif object_label:
            must.append(
                models.FieldCondition(
                    key="object_labels",
                    match=models.MatchAny(any=[object_label.lower()]),
                )
            )
        if severity:
            must.append(models.FieldCondition(key="severity", match=models.MatchValue(value=severity)))
        if start_sec is not None or end_sec is not None:
            must.append(
                models.FieldCondition(
                    key="timestamp_sec",
                    range=models.Range(gte=start_sec, lte=end_sec),
                )
            )
        if max_frame_index is not None:
            must.append(
                models.FieldCondition(
                    key="frame_index",
                    range=models.Range(lt=max_frame_index),
                )
            )
        return models.Filter(must=must) if must else None

    def search_frames(
        self,
        query: str = "",
        run_id: str | None = None,
        zone: str | None = None,
        object_label: str | None = None,
        start_sec: float | None = None,
        end_sec: float | None = None,
        severity: str | None = None,
        limit: int = 15,
    ) -> list[dict[str, Any]]:
        """Hybrid vector + payload search across indexed frames."""
        q_filter = self._build_filter(
            run_id=run_id,
            zone=zone,
            object_label=object_label,
            start_sec=start_sec,
            end_sec=end_sec,
            severity=severity,
        )
        if query.strip():
            query_vec = self.embedder.embed_text(query)
            resp = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vec,
                query_filter=q_filter,
                limit=limit,
                with_payload=True,
            )
            results = []
            for pt in resp.points:
                item = dict(pt.payload or {})
                item["score"] = round(float(pt.score), 4)
                results.append(item)
            return results

        points, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=q_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        items = [dict(pt.payload or {}) for pt in points]
        items.sort(key=lambda x: (x.get("timestamp_sec", 0.0), x.get("frame_index", 0)))
        return items

    def find_similar_entities(
        self,
        entity_text: str,
        run_id: str,
        object_label: str | None = None,
        object_labels: list[str] | None = None,
        score_threshold: float = 0.62,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Find prior frames in the same run matching an entity description (semantic Re-ID)."""
        q_filter = self._build_filter(
            run_id=run_id,
            object_label=object_label,
            object_labels=object_labels,
        )
        vec = self.embedder.embed_text(entity_text)
        resp = self.client.query_points(
            collection_name=self.collection_name,
            query=vec,
            query_filter=q_filter,
            score_threshold=score_threshold,
            limit=limit,
            with_payload=True,
        )
        return [
            {**(pt.payload or {}), "score": round(float(pt.score), 4)}
            for pt in resp.points
        ]

    def get_recent_zone_frames(
        self,
        run_id: str,
        zone: str,
        before_frame_index: int,
        limit: int = 4,
    ) -> list[dict[str, Any]]:
        """Retrieve preceding frames in the same zone for Critic multi-frame verification."""
        q_filter = self._build_filter(
            run_id=run_id,
            zone=zone,
            max_frame_index=before_frame_index,
        )
        points, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=q_filter,
            limit=max(limit * 3, 20),
            with_payload=True,
            with_vectors=False,
        )
        items = [dict(pt.payload or {}) for pt in points]
        items.sort(key=lambda x: x.get("frame_index", 0), reverse=True)
        return items[:limit]
