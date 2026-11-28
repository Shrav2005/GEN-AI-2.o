import hashlib, os, sqlite3
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from contextlib import contextmanager
import chromadb
from .config import settings
from .taxonomy import DEPARTMENT_HOSTS, infer_department, resolve_department

if settings.source_storage_mode == "persistent":
    os.makedirs(settings.chroma_path, exist_ok=True)
    client = chromadb.PersistentClient(path=settings.chroma_path)
else:
    client = chromadb.EphemeralClient()
collection = client.get_or_create_collection("pccoe_sources", metadata={"hnsw:space":"cosine"})

@contextmanager
def _lexical_db():
    """Persistent FTS index for exact terms alongside Chroma's semantic index."""
    path=Path(settings.data_path)
    path.mkdir(parents=True,exist_ok=True)
    # Lexical retrieval is an optional boost to the vector index. Keep its lock
    # wait short so a crawler write can never stall a user-facing query.
    conn=sqlite3.connect(str(path/"pccoe_lexical.sqlite3"),timeout=0.2)
    try:
        conn.execute("PRAGMA busy_timeout=200")
        conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS source_chunks USING fts5(doc_id UNINDEXED, body, title, category, department, url, academic_year, tokenize='unicode61')")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

def _normalized_terms(value):
    return " ".join(sorted(_terms(value)))

def _fts_upsert(doc_id,document,metadata):
    try:
        with _lexical_db() as conn:
            conn.execute("DELETE FROM source_chunks WHERE doc_id=?",(doc_id,))
            conn.execute("INSERT INTO source_chunks(doc_id,body,title,category,department,url,academic_year) VALUES(?,?,?,?,?,?,?)",(
                doc_id,_normalized_terms(document),_normalized_terms(metadata.get("title","")),
                _normalized_terms(metadata.get("category","")),_normalized_terms(metadata.get("department","")),
                _normalized_terms(metadata.get("url","")),_normalized_terms(metadata.get("academic_year") or "")))
    except (sqlite3.Error, OSError):
        # Chroma remains the source of truth; lexical indexing is an additional
        # retrieval signal and should never interrupt a successful crawl.
        return

def _fts_delete(doc_ids):
    if not doc_ids: return
    try:
        with _lexical_db() as conn:
            conn.executemany("DELETE FROM source_chunks WHERE doc_id=?",[(value,) for value in doc_ids])
    except (sqlite3.Error,OSError):
        return

def _fts_search(query,limit):
    terms=sorted(_terms(query))
    if not terms: return []
    quoted=['"'+term.replace('"','')+'"' for term in terms]
    expressions=[]
    # Exact multi-keyword retrieval is essential for names/roles and document
    # questions. Keep the broad OR pass as recall backstop when wording differs
    # or query terms span adjacent chunks.
    if len(quoted)>=2: expressions.append((" AND ".join(quoted),2.0))
    expressions.append((" OR ".join(quoted),1.0))
    try:
        with _lexical_db() as conn:
            # Never rebuild the corpus inside a search request. During ingestion,
            # Chroma and FTS are updated sequentially, so their counts can differ
            # briefly; rebuilding here made every query scan and rewrite the
            # entire (large) vector corpus. Missing FTS rows simply fall back to
            # dense retrieval and are populated by subsequent ingestion.
            fused={}
            for expression,weight in expressions:
                rows=conn.execute("SELECT doc_id,bm25(source_chunks,0,1,4,2,1,2,1) AS rank FROM source_chunks WHERE source_chunks MATCH ? ORDER BY rank LIMIT ?",(expression,limit)).fetchall()
                for position,(doc_id,_) in enumerate(rows,1):
                    fused[doc_id]=fused.get(doc_id,0.0)+weight/(10+position)
            ranked=sorted(fused.items(),key=lambda item:item[1],reverse=True)
            return [(doc_id,-score) for doc_id,score in ranked[:limit]]
    except (sqlite3.Error,OSError):
        return []

_STOPWORDS = {"what", "where", "when", "which", "who", "does", "is", "are", "the", "and", "for", "from", "about", "tell", "show", "give", "find", "can", "you", "me", "college", "information", "please", "with", "that", "this", "have", "has", "how", "much", "many", "document", "documents", "available", "list", "get", "provide", "pccoe", "pccoepune", "per", "of", "in", "on", "at", "to", "a", "an", "my", "your", "their", "its", "all", "year"}

_SYNONYMS = {"fourth": "final", "4th": "final", "curriculum": "syllabus", "curricula": "syllabus", "subjects": "subject", "systems": "system", "3rd": "third", "ty": "third", "te": "third", "2nd": "second", "sy": "second", "se": "second", "1st": "first", "fy": "first", "fe": "first", "fees": "fee", "tuition": "fee", "charges": "fee", "cost": "fee", "costs": "fee", "price": "fee", "prices": "fee", "engg": "engineering", "curriculums": "syllabus", "courses": "course", "branches": "branch", "departments": "department", "semesters": "semester", "programmes": "program", "programs": "program"}
_SHORT_TERMS = {"ai", "it", "cs", "cse", "entc", "gpa", "cgpa", "ml", "ds", "fe", "me", "be", "hod", "mtech", "btech", "ty", "te", "sy", "se", "fy", "3rd", "2nd", "1st",
                # Short but meaningful admissions, fee and academic terms. Dropping them
                # removed the fee/CAP/ERP keyword from exact-match lexical search.
                "fee", "cap", "erp", "lab", "nss", "gre", "gate", "mca", "ebc", "tfws", "sem", "ug", "pg", "phd"}

_QUERY_TOPICS=(
    ("Tuition and fees",r"\b(fees?|tuition|cost|charges?|payment|refund)\b"),
    ("Admissions",r"\b(admission|eligibility|cap|entrance|cut.?off|application)\b"),
    ("Scholarships and financial aid",r"\b(scholarship|tfws|ebc|freeship|financial aid)\b"),
    ("Syllabus and curriculum",r"\b(syllabus|curriculum|course structure|course content|units?)\b"),
    ("Academic calendars and schedules",r"\b(calendar|timetable|schedule|semester start)\b"),
    ("Examinations and assessment",r"\b(exam|examination|assessment|revaluation|result)\b"),
    ("Academic regulations and attendance",r"\b(attendance|progression|regulation|promotion|backlog)\b"),
    ("Placements and careers",r"\b(placement|internship|package|salary|recruit(?:s|er|ers|ing|ment)?|career)\b"),
    ("Faculty and official contacts",r"\b(faculty|staff|professor|teacher|hod|head of department|email|phone|contact)\b"),
    ("Hostel and accommodation",r"\b(hostel|accommodation|mess|warden)\b"),
    ("Campus facilities",r"\b(facility|facilities|library|laboratory|labs?|wifi|medical|infrastructure)\b"),
    ("Notices and circulars",r"\b(notice|circular|announcement|deadline|last date)\b"),
    ("Student welfare and safety",r"\b(grievance|anti.?ragging|counselling|welfare|safety|complaint)\b"),
    ("Programs and departments",r"\b(programs?|courses?|branches|departments?|ug|pg|undergraduate|postgraduate|intake)\b"),
    ("Research, projects and innovation",r"\b(research|project|incubation|innovation|patent)\b"),
    ("Alumni",r"\b(alumni|alumnus|alumna)\b"),
    ("Student activities and events",r"\b(clubs?|chapters?|societies|student organizations?|events?)\b"),
    ("ERP and student services",r"\b(erp|student portal|login|portal)\b"),
    ("Transportation and campus directions",r"\b(address|directions?|campus|visitor|transport|bus route)\b"),
)

def _query_topics(query):
    return {category for category,pattern in _QUERY_TOPICS if re.search(pattern,query,re.I)}

def _terms(value):
    words = set()
    tokens=[]
    current=[]
    for character in unicodedata.normalize("NFC",str(value).lower()):
        category=unicodedata.category(character)
        if category[0] in {"L","N"} or (category[0]=="M" and current):
            current.append(character)
        elif current:
            tokens.append("".join(current))
            current=[]
    if current:
        tokens.append("".join(current))
    for word in tokens:
        word = _SYNONYMS.get(word, word)
        # Length rules are for short English tokens (e.g. "is", "ty"); a two-letter
        # Devanagari word such as "फी" (fee) is meaningful and must be kept.
        if word.isascii() and ((len(word) <= 3 and word not in _SHORT_TERMS and word not in {"third","second","first"}) or word in _STOPWORDS):
            continue
        if not word.isascii() and word in _STOPWORDS:
            continue
        if word.isascii() and word.endswith("ies") and len(word) > 5:
            word = word[:-3] + "y"
        elif word.isascii() and word.endswith("s") and not word.endswith("ss") and len(word) > 5:
            word = word[:-1]
        words.add(word)
    return words

def _year_ranges(value):
    ranges=[]
    for start,end in re.findall(r"\b(20\d{2})\s*[-–/]\s*(\d{2}|20\d{2})\b",value or ""):
        ranges.append((int(start),int(start[:2]+end) if len(end)==2 else int(end)))
    return ranges

def _chunks(text, size=1150, overlap=160):
    """Chunk by paragraph/sentence boundaries so course units and table rows stay readable."""
    paragraphs = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    if not paragraphs:
        paragraphs = [" ".join(text.split())]
    units = []
    for paragraph in paragraphs:
        if len(paragraph) <= size:
            units.append(paragraph)
            continue
        sentences = re.split(r"(?<=[.!?])\s+|(?<=\|)\s+", paragraph)
        current = ""
        for sentence in sentences:
            if len(current) + len(sentence) + 1 <= size:
                current = (current + " " + sentence).strip()
                continue
            if current:
                units.append(current)
            while len(sentence) > size:
                cut = sentence.rfind(" ", 0, size)
                cut = cut if cut > size // 2 else size
                units.append(sentence[:cut].strip())
                sentence = sentence[cut:].strip()
            current = sentence
        if current:
            units.append(current)
    chunks, current = [], ""
    for unit in units:
        if current and len(current) + len(unit) + 1 > size:
            chunks.append(current)
            carry=max(0,min(overlap,size-len(unit)-1))
            current = (current[-carry:] + " " + unit).strip() if carry else unit
        else:
            current = (current + "\n" + unit).strip()
    if current:
        chunks.append(current)
    return chunks

def add_document(text, metadata):
    """Index one source incrementally; replace stale chunks only after changed chunks upsert."""
    if settings.source_storage_mode != "persistent":
        return 0
    text="\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())
    if not text: return 0
    chunks=_chunks(text)
    url=metadata.get("url") or "local://"+metadata.get("title","untitled")
    source_key=metadata.get("source_key") or url
    source_id=metadata.get("source_id") or source_key
    existing=collection.get(where={"source_id":source_id},include=["metadatas"])
    # One-time compatibility for legacy records only; other page records from this
    # same PDF must never be mistaken for the current page's chunks.
    if not existing.get("ids"):
        legacy=collection.get(where={"url":url},include=["metadatas"])
        pairs=[(doc_id,meta) for doc_id,meta in zip(legacy.get("ids",[]),legacy.get("metadatas",[])) if not meta.get("source_id")]
        existing={"ids":[pair[0] for pair in pairs],"metadatas":[pair[1] for pair in pairs]}
    old={m.get("chunk"): (doc_id,m.get("chunk_hash")) for doc_id,m in zip(existing.get("ids",[]),existing.get("metadatas",[]))}
    changed_docs=[]; changed_metas=[]; changed_ids=[]; metadata_ids=[]; metadata_values=[]; metadata_documents=[]
    document_hash=hashlib.sha256(text.encode()).hexdigest()
    for i,chunk in enumerate(chunks):
        chunk_hash=hashlib.sha256(chunk.encode()).hexdigest()
        stable_id=hashlib.sha256((source_id+"::"+str(i)).encode()).hexdigest()
        metadatum={**metadata,"url":url,"source_key":source_key,"source_id":source_id,"chunk":i,"chunk_hash":chunk_hash,"content_hash":document_hash,"source_version":metadata.get("source_version") or document_hash,"chunk_count":len(chunks)}
        if i in old and old[i][1]==chunk_hash and old[i][0]==stable_id:
            metadata_ids.append(stable_id); metadata_values.append(metadatum); metadata_documents.append(chunk)
            continue
        changed_ids.append(stable_id)
        changed_docs.append(chunk)
        changed_metas.append(metadatum)
    if changed_ids:
        collection.upsert(ids=changed_ids,documents=changed_docs,metadatas=changed_metas)
        for doc_id,document,metadatum in zip(changed_ids,changed_docs,changed_metas): _fts_upsert(doc_id,document,metadatum)
    if metadata_ids:
        collection.update(ids=metadata_ids,metadatas=metadata_values)
        for doc_id,document,metadatum in zip(metadata_ids,metadata_documents,metadata_values): _fts_upsert(doc_id,document,metadatum)
    stable_ids={i:hashlib.sha256((source_id+"::"+str(i)).encode()).hexdigest() for i in range(len(chunks))}
    stale=[doc_id for index,(doc_id,_) in old.items() if index>=len(chunks) or doc_id!=stable_ids[index]]
    if stale:
        collection.delete(ids=stale); _fts_delete(stale)
    return len(changed_ids)

def remove_document(source_url):
    ids=set()
    for field in ("url", "source_key"):
        existing=collection.get(where={field:source_url},include=[])
        ids.update(existing.get("ids",[]))
    if ids: collection.delete(ids=list(ids)); _fts_delete(ids)
    return len(ids)

def remove_source_id(source_id):
    existing=collection.get(where={"source_id":source_id},include=[])
    ids=existing.get("ids",[])
    if ids: collection.delete(ids=ids); _fts_delete(ids)
    return len(ids)

def rebuild_lexical_index(batch_size=500):
    """Regenerate every FTS row from Chroma (run once after tokenizer changes).

    Incremental ingestion only rewrites chunks whose text changed, so rows that
    were built with the older tokenizer (for example Devanagari text) would stay
    stale until those pages changed. This rebuilds the whole lexical index.
    """
    total = collection.count()
    offset = 0
    rows_written = 0
    while offset < total:
        batch = collection.get(limit=batch_size, offset=offset, include=["documents", "metadatas"])
        ids = batch.get("ids", []) or []
        if not ids:
            break
        try:
            with _lexical_db() as conn:
                conn.executemany("DELETE FROM source_chunks WHERE doc_id=?", [(doc_id,) for doc_id in ids])
                conn.executemany(
                    "INSERT INTO source_chunks(doc_id,body,title,category,department,url,academic_year) VALUES(?,?,?,?,?,?,?)",
                    [(doc_id, _normalized_terms(document), _normalized_terms(meta.get("title", "")),
                      _normalized_terms(meta.get("category", "")), _normalized_terms(meta.get("department", "")),
                      _normalized_terms(meta.get("url", "")), _normalized_terms(meta.get("academic_year") or ""))
                     for doc_id, document, meta in zip(ids, batch.get("documents", []), batch.get("metadatas", []))],
                )
            rows_written += len(ids)
        except (sqlite3.Error, OSError):
            raise
        offset += len(ids)
    return rows_written

def search(query, limit=5):
    if collection.count()==0: return []
    # Dense retrieval is good at paraphrases, while lexical matching is better
    # for exact course codes, dates, amounts and document titles. Retrieve a
    # broad candidate pool, then fuse both signals instead of trusting either.
    candidate_pool=min(max(limit * 6, 80), 240, collection.count())
    dense_result=collection.query(query_texts=[query],n_results=candidate_pool,include=["documents","metadatas","distances"])
    dense_rows={}
    for index,(doc_id,doc,meta,distance) in enumerate(zip(dense_result["ids"][0],dense_result["documents"][0],dense_result["metadatas"][0],dense_result["distances"][0])):
        dense_rows[doc_id]={"text":doc,"metadata":meta,"score":1-float(distance),"dense_rank":index+1}
    lexical=_fts_search(query,candidate_pool)
    lexical_ids=[doc_id for doc_id,_ in lexical]
    lexical_ranks={doc_id:index+1 for index,(doc_id,_) in enumerate(lexical)}
    missing=[doc_id for doc_id in lexical_ids if doc_id not in dense_rows]
    if missing:
        lexical_docs=collection.get(ids=missing,include=["documents","metadatas"])
        for doc_id,doc,meta in zip(lexical_docs.get("ids",[]),lexical_docs.get("documents",[]),lexical_docs.get("metadatas",[])):
            dense_rows[doc_id]={"text":doc,"metadata":meta,"score":0.0,"dense_rank":None}
    rows=[]
    terms=_terms(query)
    expected_topics=_query_topics(query)
    query_phrase=" ".join(re.findall(r"[a-zA-Z0-9]+",query.lower()))
    academic_year=re.search(r"\b20\d{2}\s*[-–/]\s*(?:\d{2}|20\d{2})\b",query)
    requested_year_ranges=_year_ranges(query)
    for doc_id,row in dense_rows.items():
        doc=row["text"]; meta=row["metadata"]
        title_terms=_terms(str(meta.get("title",""))+" "+str(meta.get("url","")))
        evidence_terms=_terms(doc) | title_terms | _terms(str(meta.get("category",""))+" "+str(meta.get("department","")))
        matched=terms & evidence_terms
        overlap=len(matched)
        row["lexical_overlap"]=overlap
        coverage=overlap / len(terms) if terms else 0
        title_coverage=len(terms & title_terms)/len(terms) if terms else 0
        row["coverage"]=coverage
        # Prefer a chunk whose individual sentence/table row contains the
        # query's key terms together. This helps distinguish a specific fact
        # row from a long, loosely related page or shared site navigation.
        line_coverage=max((len(terms&_terms(line))/len(terms) for line in doc.splitlines() if line.strip() and not line.lstrip().lower().startswith("link:")),default=0) if terms else 0
        content_lower=re.sub(r"[^a-z0-9 ]+"," ",doc.lower())
        phrase_match=bool(query_phrase and len(query_phrase)>5 and query_phrase in content_lower)
        dense=max(0.0,min(1.0,row["score"]))
        lexical_rank=lexical_ranks.get(doc_id)
        lexical_signal=(1/(1+0.04*(lexical_rank-1))) if lexical_rank else 0
        row["line_coverage"]=line_coverage
        row["rank_score"]=(0.38*dense)+(0.26*coverage)+(0.14*line_coverage)+(0.10*title_coverage)+(0.10*lexical_signal)+(0.02*phrase_match)
        category=str(meta.get("category", ""))
        if expected_topics:
            if category in expected_topics:
                row["rank_score"]+=0.08
            else:
                row["rank_score"]*=0.55
        # Current staff/role questions are time-sensitive. Prefer source pages
        # that explicitly carry a newer academic-year range, and down-rank
        # dated historical minutes when a current roster is available.
        current_role_query=bool(re.search(r"\bhod\b|head\s+of\s+department|department\s+head",query,re.I))
        if current_role_query:
            year_text=" ".join((str(meta.get("academic_year") or ""),str(meta.get("title") or ""),doc[:12000]))
            ranges=re.findall(r"\b(20\d{2})\s*[-–/]\s*(\d{2}|20\d{2})\b",year_text)
            end_years=[]
            for start,end in ranges:
                end_year=int(start[:2]+end) if len(end)==2 else int(end)
                end_years.append(end_year)
            if end_years:
                recency=max(end_years)-datetime.now().year
                row["rank_score"]+=max(-0.24,min(0.5,0.3+0.06*recency))
            else:
                # An undated policy/manual may be useful background, but it
                # should lose to an explicitly period-stamped current roster.
                row["rank_score"]-=0.12
            # Tables often include a roster row but are categorized as
            # admissions, governance or examinations. Give a small relation
            # boost when the same passage contains both the role and query
            # terms, independent of that page-level taxonomy.
            if re.search(r"\bHOD\b|head\s+of\s+(?:the\s+)?department",doc,re.I):
                row["rank_score"]+=0.08
        row["lexical_rank"]=lexical_rank
        if academic_year:
            expected=re.sub(r"\s+","",academic_year.group(0)).replace("–","-").replace("/","-")
            indexed_year=re.sub(r"\s+","",str(meta.get("academic_year") or "")).replace("–","-").replace("/","-")
            if indexed_year and expected not in indexed_year and indexed_year not in expected:
                row["rank_score"]*=0.72
        if requested_year_ranges:
            year_evidence=" ".join((str(meta.get("academic_year") or ""),str(meta.get("title","")),
                                    str(meta.get("url","")),doc))
            found_year_ranges=_year_ranges(year_evidence)
            if found_year_ranges and requested_year_ranges[0] not in found_year_ranges:
                row["rank_score"]*=0.60
        rows.append(row)
    requested_department=resolve_department(query)
    expected_department=requested_department[1] if requested_department else None
    if expected_department:
        for row in rows:
            metadata_department=str(row["metadata"].get("department") or "")
            source_department=metadata_department if metadata_department and metadata_department.casefold()!="institution-wide" else infer_department(row["metadata"].get("url",""))
            if source_department==expected_department:
                row["rank_score"]+=0.12
            elif source_department=="Institution-wide":
                # Keep college-wide material in the candidate pool. The
                # answer-stage evidence filter decides whether its content
                # actually supports the requested topic and labels its scope.
                row["rank_score"]+=0.01
            else:
                row["rank_score"]-=0.16
    if re.search(r"\bHOD\b|head\s+of\s+department|department\s+head",query,re.I):
        aliases={expected_department.lower()} if expected_department else set()
        if expected_department:
            aliases.update(alias.lower() for alias,label in DEPARTMENT_HOSTS.items() if label.lower()==expected_department.lower())
        aliases={alias for alias in aliases if len(alias)>2}
        role_pattern=re.compile(r"\bHOD\b|head\s+of\s+(?:the\s+)?department|department\s+head",re.I)
        for row in rows:
            lines=[line for line in row["text"].splitlines() if line.strip() and not line.lstrip().lower().startswith("link:")]
            direct=any(role_pattern.search(line) and any(re.search(r"(?<![a-z])"+re.escape(alias)+r"(?![a-z])",line,re.I) for alias in aliases) for line in lines)
            row["direct_role_match"]=direct
            if direct: row["rank_score"]+=0.20
            elif role_pattern.search(row["text"]): row["rank_score"]-=0.08
    for row in rows:
        row["rank_score"]=max(0.0,min(1.0,row["rank_score"]))
    return sorted(rows,key=lambda row:row["rank_score"],reverse=True)[:limit]

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Maintenance utilities for the PCCOE index.")
    parser.add_argument("--rebuild-lexical", action="store_true", help="Rebuild the SQLite FTS index from Chroma.")
    args = parser.parse_args()
    if args.rebuild_lexical:
        print(f"Rebuilt lexical rows: {rebuild_lexical_index()}")
    else:
        parser.print_help()
