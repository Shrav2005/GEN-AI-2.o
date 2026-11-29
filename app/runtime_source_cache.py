"""Bounded persistent cache for recently fetched public PCCOE source text."""
import hashlib
import json
import re
import sqlite3
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from math import log
from pathlib import Path
from urllib.parse import urlsplit

from .config import settings


_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_STOP_WORDS = {
    "a", "an", "and", "are", "for", "from", "in", "is", "it", "of", "on",
    "or", "the", "to", "with", "pccoe", "pccoepune", "please", "tell", "show",
    "give", "find", "list", "all", "what", "which", "where", "when", "how",
}


@contextmanager
def _database():
    if not settings.runtime_source_cache_enabled:
        raise RuntimeError("Runtime source cache is disabled")
    path = Path(settings.data_path) / "runtime_source_cache.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=5)
    db.execute("PRAGMA busy_timeout=5000")
    db.execute(
        """CREATE TABLE IF NOT EXISTS runtime_sources (
            url TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            fetched_at TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            parsing_status TEXT NOT NULL,
            source_type TEXT NOT NULL DEFAULT '',
            failure_reason TEXT NOT NULL DEFAULT '',
            documents_json TEXT NOT NULL,
            byte_size INTEGER NOT NULL
        )"""
    )
    existing_columns={
        row[1] for row in db.execute("PRAGMA table_info(runtime_sources)")
    }
    if "source_type" not in existing_columns:
        db.execute(
            "ALTER TABLE runtime_sources ADD COLUMN source_type TEXT NOT NULL DEFAULT ''"
        )
    if "failure_reason" not in existing_columns:
        db.execute(
            "ALTER TABLE runtime_sources ADD COLUMN failure_reason TEXT NOT NULL DEFAULT ''"
        )
    db.execute(
        "CREATE INDEX IF NOT EXISTS runtime_sources_fetched_at "
        "ON runtime_sources(fetched_at)"
    )
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def _url_allowed(url):
    try:
        parsed = urlsplit(url)
        host = (parsed.hostname or "").casefold()
        domains = [
            item.strip().casefold().lstrip(".")
            for item in settings.allowed_domains.split(",")
            if item.strip()
        ]
        return (
            parsed.scheme == "https"
            and not parsed.username
            and not parsed.password
            and any(host == domain or host.endswith("." + domain) for domain in domains)
        )
    except (TypeError, ValueError):
        return False


def _normalized_documents(documents):
    normalized = []
    for text, metadata in documents:
        if not text or not isinstance(metadata, dict):
            continue
        url = str(metadata.get("url") or metadata.get("source_key") or "")
        if not _url_allowed(url):
            continue
        cleaned = "\n".join(
            " ".join(line.split()) for line in str(text).splitlines() if line.strip()
        )
        if cleaned:
            normalized.append((cleaned, {**metadata, "url": url}))
    return normalized


def save_source(url, documents, parsing_status="parsed", fetched_at=None):
    """Persist parsed public source text and trace metadata under its canonical URL."""
    if not _url_allowed(url):
        return False
    normalized = _normalized_documents(documents)
    if not normalized:
        return False
    fetched_at = fetched_at or datetime.now(timezone.utc).isoformat()
    content = "\n\n".join(text for text, _ in normalized)
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    title = next(
        (str(metadata.get("title")) for _, metadata in normalized if metadata.get("title")),
        url,
    )
    source_type = next(
        (str(metadata.get("type")) for _, metadata in normalized if metadata.get("type")),
        "",
    )
    payload = []
    for text, metadata in normalized:
        payload.append((
            text,
            {
                **metadata,
                "url": url,
                "fetched_at": fetched_at,
                "content_hash": content_hash,
                "parsing_status": parsing_status,
            },
        ))
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    byte_size = len(encoded.encode("utf-8"))
    if byte_size > settings.runtime_source_max_bytes:
        return False
    with _database() as db:
        db.execute(
            """INSERT INTO runtime_sources
                (url,title,fetched_at,content_hash,parsing_status,source_type,
                 failure_reason,documents_json,byte_size)
                VALUES(?,?,?,?,?,?,?,?,?)
                ON CONFLICT(url) DO UPDATE SET
                    title=excluded.title,
                    fetched_at=excluded.fetched_at,
                    content_hash=excluded.content_hash,
                    parsing_status=excluded.parsing_status,
                    source_type=excluded.source_type,
                    failure_reason=excluded.failure_reason,
                    documents_json=excluded.documents_json,
                    byte_size=excluded.byte_size""",
            (url, title, fetched_at, content_hash, parsing_status, source_type, "", encoded, byte_size),
        )
        _prune(db)
    return True


def record_failure(
    url,
    parsing_status,
    fetched_at=None,
    title=None,
    source_type=None,
    failure_reason=None,
):
    """Record an unsuccessful parse without retaining unparsed response bytes."""
    if not _url_allowed(url):
        return False
    fetched_at = fetched_at or datetime.now(timezone.utc).isoformat()
    with _database() as db:
        db.execute(
            """INSERT INTO runtime_sources
                (url,title,fetched_at,content_hash,parsing_status,source_type,
                 failure_reason,documents_json,byte_size)
                VALUES(?,?,?,?,?,?,?,'[]',0)
                ON CONFLICT(url) DO UPDATE SET
                    title=excluded.title,
                    fetched_at=excluded.fetched_at,
                    content_hash='',
                    parsing_status=excluded.parsing_status,
                    source_type=excluded.source_type,
                    failure_reason=excluded.failure_reason,
                    documents_json=excluded.documents_json,
                    byte_size=0""",
            (
                url,
                str(title or url)[:500],
                fetched_at,
                "",
                parsing_status,
                str(source_type or "").upper()[:20],
                " ".join(str(failure_reason or "").split())[:240],
            ),
        )
        _prune(db)
    return True


def _prune(db):
    maximum = max(1, settings.runtime_source_cache_max_sources)
    db.execute(
        """DELETE FROM runtime_sources
        WHERE url IN (
            SELECT url FROM runtime_sources
            ORDER BY fetched_at DESC LIMIT -1 OFFSET ?
        )""",
        (maximum,),
    )
    total = db.execute(
        "SELECT COALESCE(SUM(byte_size),0) FROM runtime_sources"
    ).fetchone()[0]
    while total > settings.runtime_source_cache_max_bytes:
        row = db.execute(
            "SELECT url,byte_size FROM runtime_sources ORDER BY fetched_at LIMIT 1"
        ).fetchone()
        if not row:
            break
        db.execute("DELETE FROM runtime_sources WHERE url=?", (row[0],))
        total -= row[1]


def _fresh_cutoff(max_age_minutes=None):
    age = max_age_minutes if max_age_minutes is not None else settings.runtime_source_cache_ttl_minutes
    return (datetime.now(timezone.utc) - timedelta(minutes=max(1, age))).isoformat()


def get_source(url, max_age_minutes=None):
    """Return parsed chunks for a recently fetched source; expired records are excluded."""
    if not _url_allowed(url):
        return []
    with _database() as db:
        row = db.execute(
            """SELECT documents_json FROM runtime_sources
            WHERE url=? AND fetched_at>=? AND parsing_status='parsed'""",
            (url, _fresh_cutoff(max_age_minutes)),
        ).fetchone()
    if not row:
        return []
    try:
        payload = json.loads(row[0])
    except (TypeError, ValueError):
        return []
    return [
        {"text": text, "metadata": metadata, "score": 0.0, "rank_score": 0.0, "cached": True}
        for text, metadata in payload
        if text and isinstance(metadata, dict)
    ]


def search_sources(query, limit=8, include_expired=False):
    """Rank cached pages using field-weighted, inverse-frequency term coverage."""
    from .store import _terms

    query_terms = _terms(query)
    if not query_terms:
        return []
    with _database() as db:
        rows = db.execute(
            """SELECT url,title,fetched_at,content_hash,parsing_status,documents_json
            FROM runtime_sources ORDER BY fetched_at DESC LIMIT ?""",
            (max(1, settings.runtime_source_cache_max_sources),),
        ).fetchall()
    cutoff = _fresh_cutoff()
    candidates = []
    for url, title, fetched_at, content_hash, parsing_status, encoded in rows:
        try:
            documents = json.loads(encoded)
        except (TypeError, ValueError):
            continue
        fresh = fetched_at >= cutoff and parsing_status == "parsed"
        if not fresh and not include_expired:
            continue
        title_terms=_terms(title)
        url_terms=_terms(urlsplit(url).path.replace("/"," ").replace("-"," ").replace("_"," "))
        body_terms=set()
        metadata_rows=[]
        body_text=[]
        for text,metadata in documents:
            if not isinstance(metadata,dict):
                continue
            metadata_rows.append(metadata)
            if text:
                body_text.append(str(text)[:4000])
        body_terms=_terms(" ".join(body_text))
        category=Counter(
            str(metadata.get("category"))
            for metadata in metadata_rows
            if metadata.get("category")
        ).most_common(1)
        department=Counter(
            str(metadata.get("department"))
            for metadata in metadata_rows
            if metadata.get("department")
        ).most_common(1)
        academic_year=Counter(
            str(metadata.get("academic_year"))
            for metadata in metadata_rows
            if metadata.get("academic_year")
        ).most_common(1)
        source_type=Counter(
            str(metadata.get("type"))
            for metadata in metadata_rows
            if metadata.get("type")
        ).most_common(1)
        candidates.append({
            "url": url,
            "title": title,
            "fetched_at": fetched_at,
            "content_hash": content_hash,
            "parsing_status": parsing_status,
            "fresh": fresh,
            "category":category[0][0] if category else None,
            "department":department[0][0] if department else None,
            "academic_year":academic_year[0][0] if academic_year else None,
            "type":source_type[0][0] if source_type else None,
            "title_terms":title_terms,
            "url_terms":url_terms,
            "body_terms":body_terms,
        })
    document_frequency=Counter(
        term
        for candidate in candidates
        for term in query_terms
        if term in candidate["title_terms"]|candidate["url_terms"]|candidate["body_terms"]
    )
    query_weight=sum(
        1+log((len(candidates)+1)/(document_frequency.get(term,0)+1))
        for term in query_terms
    )
    for candidate in candidates:
        weighted_match=0.0
        matched_terms=set()
        for term in query_terms:
            idf=1+log((len(candidates)+1)/(document_frequency.get(term,0)+1))
            field_weight=(
                3*float(term in candidate["title_terms"])
                +2*float(term in candidate["url_terms"])
                +float(term in candidate["body_terms"])
            )/6
            if field_weight:
                matched_terms.add(term)
                weighted_match+=idf*field_weight
        coverage=len(matched_terms)/len(query_terms)
        candidate["score"]=(
            0.72*weighted_match/max(query_weight,1e-9)
            +0.28*coverage
        )
        del candidate["title_terms"]
        del candidate["url_terms"]
        del candidate["body_terms"]
        if candidate["score"]<0.08:
            candidate["skip"]=True
    candidates=[candidate for candidate in candidates if not candidate.pop("skip",False)]
    return sorted(
        candidates,
        key=lambda item: (item["fresh"], item["score"], item["fetched_at"]),
        reverse=True,
    )[:max(1, limit)]


def cache_status():
    with _database() as db:
        row = db.execute(
            """SELECT COUNT(*),COALESCE(SUM(byte_size),0),
                MAX(fetched_at),SUM(CASE WHEN parsing_status!='parsed' THEN 1 ELSE 0 END)
            FROM runtime_sources"""
        ).fetchone()
        failures=db.execute(
            """SELECT url,title,fetched_at,parsing_status,source_type,failure_reason
            FROM runtime_sources WHERE parsing_status!='parsed'
            ORDER BY fetched_at DESC LIMIT 10"""
        ).fetchall()
    return {
        "sources": row[0],
        "bytes": row[1],
        "latest_fetch": row[2],
        "parse_failures": row[3] or 0,
        "recent_parse_failures":[
            {
                "url":url,
                "title":title,
                "fetched_at":fetched_at,
                "parsing_status":parsing_status,
                "type":source_type,
                "reason":failure_reason,
            }
            for url,title,fetched_at,parsing_status,source_type,failure_reason in failures
        ],
        "ttl_minutes": settings.runtime_source_cache_ttl_minutes,
        "ttl_hours": settings.runtime_source_cache_ttl_minutes / 60,
        "max_sources": settings.runtime_source_cache_max_sources,
        "max_bytes": settings.runtime_source_cache_max_bytes,
        "max_pages_per_query": settings.runtime_source_max_pages,
        "max_response_bytes": settings.runtime_source_max_bytes,
    }