# PCCOE College Knowledge Assistant

A PCCOE-focused assistant with account-based login, private conversation history, and query-time access to official PCCOE pages. It searches the local index first, then performs bounded discovery and fetches relevant official sources when the evidence is insufficient. Accounts and chat transcripts are stored locally in SQLite.

## Start the project

1. Install Python 3.11+ dependencies with `pip install -r requirements.txt` and JavaScript dependencies with `npm install`.
2. Copy `.env.example` to `.env`. Set `JWT_SECRET_KEY` to a random value of at least 32 characters (for example, generate one with `python -c "import secrets; print(secrets.token_urlsafe(48))"`). Keep `.env` private.
3. Configure `GEMINI_API_KEY` or `GROQ_API_KEY` for model-assisted source discovery, query planning, and written answers. With `LLM_PROVIDER=auto`, Gemini is preferred, then Groq. Without a key, official configured seeds, cached pages, site links, and sitemaps can still be used with extractive answers.
4. Start the API with `uvicorn app.main:app --reload --port 8000`.
5. In a second terminal, run `npm run dev`; open the Vite URL printed in that terminal, create an account, and sign in.

Keep `.env` private. Production must set `ENVIRONMENT=production`, a stable `JWT_SECRET_KEY`, and `FRONTEND_ORIGIN` to the HTTPS app origin. Production cookies are Secure/HttpOnly, API documentation is disabled, and the API should be served only behind HTTPS. Do not use the development fallback JWT key in production.

### Windows quick start

After dependencies are installed, run `powershell -ExecutionPolicy Bypass -File .\start-project.ps1` from the project folder. The launcher selects free local ports, opens separate PowerShell windows for the API and frontend, configures the frontend proxy to that API, waits for both servers to respond, and prints the app URL. Use the printed URL if another project is already using the default ports. Leave both server windows open while using the app; closing them stops their respective server.

Add a private `GEMINI_API_KEY` or `GROQ_API_KEY` to `.env` for model-assisted live discovery, LLM-generated answers, and cloud scanned-PDF OCR. The bounded official-source fallback does not require a provider key.

## PCCOE source updates

The crawler is restricted to PCCOE Pune's main site and its official department, research, special-interest-group and i-MACE hosts. Unrelated institutions in the PCET group, including PCCOER, are excluded even when pages link to them. The host allowlist is applied to discovered links, sitemap entries and redirects; each allowed host's `robots.txt` remains authoritative.

The default `SOURCE_STORAGE_MODE=persistent` and `CRAWL_MODE=persistent` keep the official PCCOE source index on disk and run the bounded crawler in the background while the API is running. It resumes saved crawl work at startup and refreshes according to `CRAWL_INTERVAL_HOURS` (24 hours by default); set `SOURCE_STORAGE_MODE=memory` or `CRAWL_MODE=on_demand_memory` to disable persistent crawling. The crawler respects each host's `robots.txt`; it does not bypass login pages or fetch authenticated admin/ERP content. After local retrieval is insufficient, the configured model can interpret the question and recent conversation and produce up to three bounded search phrases. The original wording and explicit constraints are retained; planner output is used only as a search hint, never as evidence. Discovery searches the persistent source cache first, then uses those hints and any already-retrieved official passages to find complementary sources. Candidate ranking uses query-to-title/path/host relevance, explicit department scope, requested academic year, and cache freshness rather than requiring a manually assigned topic category. Department-scoped questions can still use relevant institution-wide sources, but not another department's pages. Cache search uses inverse-frequency weighting so distinctive terms count more than common ones. Runtime fetching defaults to two concurrent candidate pages and a maximum of four source pages per question, including at most one query-relevant linked document per fetched page. Responses, redirects, host permissions, payload sizes, page counts, and total discovery time are bounded. Supported HTML, JSON/XML, PDF, Office, and CSV content is parsed with headings, list markers, table labels/values, and PDF page numbers retained where available.

Persistent mode also refreshes current facts at query time. Fee questions fetch PCCOE's official fee listing and a bounded set of query-matching linked schedules into the same persistent index before parsing the answer. HOD questions refresh the exact official roster/profile used for the answer. These checks supplement the scheduled crawler; they do not switch the app to memory-only mode. A recent successful fetch is reused for the configured runtime-cache window.

Linked-file discovery follows relevant official page links and sitemap entries within the same host, domain, and robots rules. Both the persistent crawler and runtime refresh route supported PDF, DOCX, PPTX, XLSX, CSV, TXT, and Markdown downloads through the shared extractor; MIME type and safe `Content-Disposition` filenames are used when a URL has no file extension. Parsed text is indexed with HTML text. PDF pages remain separate citations, spreadsheet sheets and presentation slides retain section metadata, and source records include type, URL, title, fetch time, and parse status. A failed parse is not indexed as readable content; the persistent crawl status reports failures, and runtime cache status includes recent parse-failure reasons. Rotated PDFs with a garbled native text layer are sent through OCR and the bad text is replaced when OCR succeeds. Full-crawl downloads are capped at 40 MB and runtime responses at the configured 8 MB default; PDFs are capped at 200 pages, remote OCR at 40 pages, and CSV/spreadsheet extraction at 20,000 rows and 1,000,000 cells. Longer scans use the bundled local RapidOCR engine when available. Configure these limits with `MAX_DOCUMENT_PAGES`, `MAX_OCR_PAGES`, `MAX_DOCUMENT_ROWS`, and `MAX_DOCUMENT_CELLS`.

Parsed public source text is held briefly in memory and persisted separately from Chroma in `DATA_PATH/runtime_source_cache.sqlite3` so relevant pages can be reused after an API restart. Each cached source records its official URL, title, fetch time, SHA-256 content hash, and parsing status. The default cache lifetime is one minute; expired items are not treated as fresh evidence. Repeated live answers are cached for no more than one minute, and a cached page is refreshed on demand when needed. The cache is capped at 128 sources/50 MB, four source pages per query, 8 MB per response, 10 seconds per request, a 30-second total discovery budget, and two concurrent fetches by default (configurable up to eight), with a 0.25-second per-host request interval. These values can be changed with `RUNTIME_SOURCE_CACHE_TTL_MINUTES`, `RUNTIME_SOURCE_CACHE_MAX_SOURCES`, `RUNTIME_SOURCE_CACHE_MAX_BYTES`, `RUNTIME_SOURCE_MAX_BYTES`, `RUNTIME_SOURCE_MAX_PAGES`, `RUNTIME_SOURCE_MAX_CONCURRENCY`, `RUNTIME_SOURCE_TIMEOUT_SECONDS`, `RUNTIME_SOURCE_TOTAL_TIMEOUT_SECONDS`, and `RUNTIME_SOURCE_REQUEST_INTERVAL_SECONDS`. Set `RUNTIME_SOURCE_CACHE_ENABLED=false` to disable this cache. `SOURCE_STORAGE_MODE=memory` still does not open or search an old on-disk Chroma corpus or write Chroma/FTS chunks or crawl checkpoints.

Account records and per-account chat transcripts (including assistant answers and cited source links) are stored in `DATA_PATH/conversations.sqlite3`. JWTs are kept in an HttpOnly cookie rather than browser storage. Each account can create, reopen, and delete its own chats; conversation IDs are checked against the authenticated account on every request. Legacy anonymous conversations have no owner and are not exposed through the authenticated API.

The persistent source index is enabled by default, so document uploads use the existing shared source library. The status endpoint is `GET /api/scraper/status`; it reports crawl progress and runtime-cache size/freshness limits. Source inventory and coverage audit routes require the configured `X-Admin-Token`.

The SQLite account/chat store is suitable for a single-instance deployment with durable storage and backups. For multiple API replicas, move that store to a managed database and configure shared rate limiting before scaling; do not put SQLite on an arbitrary network share. Configure rate limiting, email verification/password recovery, monitoring, and an HTTPS reverse proxy before opening public registration to the internet.

On-demand parsing handles readable HTML, JSON/XML, PDFs, Office documents, and CSV when supported. PDF page metadata is retained for citations; OCR-derived text links to the source document, with page detail only when extraction provides it.

The configured seed list is used by bounded on-demand fallback discovery and by the background crawler. On-demand lookup may inspect relevant official links or a bounded portion of an advertised sitemap; it never crawls the entire site per question. Persistent crawling is limited by `MAX_CRAWL_PAGES` and `MAX_CRAWL_QUEUE_URLS`, resumes from saved checkpoints, and refreshes on the configured interval. Coverage depends on configured seeds/domains, host availability, supported document formats, crawl limits, and each host's `robots.txt`; not every PCCOE page or file is guaranteed reachable. If a public host blocks automated access, the assistant reports that it could not verify the information rather than guessing.

Cutoff questions resolve relative years such as “last year” to the last completed admission cycle, then search the local index before a bounded lookup of the official PCCOE cutoff listing and relevant linked tables. Readable first-year B.Tech PDF tables are parsed into separate branch/category/CAP-round rows with the rank, percentile, academic year, and PDF page kept together. When branch, category, or round is unspecified, the assistant reports a cited range rather than presenting one figure as universal; if the linked table does not identify the requested entrance exam, it says so rather than labeling the figures as CET-specific. Cutoff dates and values are only as current as the official source checked and the configured cache lifetime.

Fee amounts are returned from the extracted official schedule rows without a language-model rewrite. Programs, admission routes, academic years, category labels, and payable totals stay tied to their cited PDF. If the table cannot be parsed or the requested fee type is missing, the assistant abstains instead of filling gaps from unrelated search snippets. Remote OCR remains bounded by `MAX_OCR_PAGES`; larger scans use local OCR up to `MAX_DOCUMENT_PAGES` when RapidOCR is available.

The assistant assumes an unspecified college means PCCOE and grounds PCCOE-specific claims in official source passages with citations. It searches the local index first, then uses configured provider search when available and deterministic official seeds, cached source records, query-relevant links, or sitemaps as bounded fallbacks. Search-generated text is never treated as evidence. Conversation history resolves references, but previous assistant answers are not factual evidence. If an essential purpose (such as which process a document list is for) is missing from the current question and context, it asks before fetching unrelated material.

Short person/contact follow-ups retain the prior user-mentioned person for official profile lookup. Email answers are extracted from retrieved PCCOE pages: a matching profile address is labeled personal, while a department contact address is explicitly labeled as such; generic site-wide addresses do not override a more specific department address.

For every non-empty question that reaches the general PCCOE flow, the configured planner can infer intent, entities, constraints, evidence gaps, and up to three focused search queries from the wording and conversation context. The same plan informs local retrieval and, if needed, official-source discovery; one bounded evidence-aware refinement can search for missing support. Rewrites only influence retrieval and source discovery; they are never supplied as answer evidence and cannot introduce an unstated constraint. When no provider is configured or planning fails, configured official seeds, cached pages, and bounded extractive answers remain available; if evidence is still insufficient, the assistant says so.

Institution-level questions about offered courses or programs are routed to official program-listing pages rather than curriculum PDFs. Broad list requests expand freshly fetched source chunks and answer from extracted listing rows with citations; curriculum subjects are not treated as the college's program inventory. Completeness is limited to relevant official listings that are reachable and extracted.

Questions asking where to find a resource prefer its relevant official landing page. Indexed documents are included only when the query provides enough program, semester/year, or topic scope to match them; older schedules are labeled historical rather than current. Extractive fallback answers are kept to relevant passage lines, and the response only returns source references whose citation markers appear in the answer.

Image-only PDFs with little or no extractable text use configured provider OCR, then local RapidOCR when available. Model answers and live discovery use provider keys from the local `.env`; keys stay on the API server and are never sent to the browser. API docs are at `http://127.0.0.1:8000/docs`. Protected administrative endpoints use the `X-Admin-Token` header.

## How answers are produced

```mermaid
flowchart LR
  Q[Question and conversation context] --> P[Language and intent query planning]
  P --> R[Ephemeral retrieval from current live-page parses]
  R --> F[Score exact terms, meaning, department, date and source]
  F --> X[Refresh and parse the best matching official page]
  X --> W{Evidence sufficient?}
  W -->|Yes| G[LLM writes from retrieved evidence]
  W -->|No| L[Discover official PCCOE pages and linked documents]
  L --> P[Parse, memory-cache and rerun hybrid retrieval]
  P --> G
  G --> A[Readable answer with source cards]
  A --> C[Short official citations with PDF page links]
  S[Official PCCOE sites and PDFs] --> I[Crawler and document parser]
  I --> R
```

The language model does not train on, or memorize, the college website. It composes answers from sources fetched for the current request. Fetching remains limited to approved public PCCOE hosts and respects robots rules. Coverage depends on search results, host availability, supported formats, and robots permissions; the app cannot guarantee that every PCCOE page is reachable.

## Audit checkpoint

Historical retrieval evaluation on 2026-10-16 covered 104 English, Hindi, Hinglish and Marathi questions and found topic-relevant passages for 80 (77%). This was a retrieval-coverage proxy, not a factual-answer evaluation, and predates the current query-time flow. `python -m app.evaluate` evaluates a configured persistent index, not uncached live sources.

The crawler respects robots.txt. If a PCCOE host blocks automated access, its pages are not scraped; query-time search can still discover accessible official pages elsewhere on PCCOE domains. Official 2026-27 fee PDFs are included as seeds.

The local Chroma index may contain data from previous persistent crawls; live-only mode neither reads nor deletes it. `GET /api/scraper/status` reports temporary cache counts. Model availability depends on valid keys and quotas configured privately in `.env`.

## Maintenance commands

- `python -m app.evaluate_answers` scores the **answer text** against verified facts in `data/answer_bank.json`. Each item needs `must_include` groups (any spelling in a group counts) and optional `must_not_include` strings, filled from official pages after checking them. Items with no verified facts are reported as unscored and never counted as passes.

- `python -m app.store --rebuild-lexical` regenerates the SQLite FTS index for the opt-in persistent source mode only.
- `python -m app.evaluate` writes the retrieval-coverage report; `--with-planner` adds model-written queries.
- `requirements.txt` pins the versions this build was tested with. Upgrade deliberately and rerun the tests.

## Troubleshooting provider problems

- A log line `Grounded PCCOE answer generation failed; using extractive fallback` means the configured model call failed. The reason class (for example a rate-limit error) is in the same log line.
- A failed model-planning call is retried after 30 seconds rather than cached for the life of the process.
- Transient provider errors (timeouts, 5xx, connection drops) are retried up to twice with a total wait of at most six seconds. A 429 quota error is retried once for answers and not at all for query planning, which fails over to the other provider immediately.
- Page footers (campus address, phone, email) are deduplicated in the opt-in persistent source mode.
- On Windows, DNS failures appear as `getaddrinfo failed`; live lookup may fail until DNS or the source host recovers.
- Set both `SOURCE_STORAGE_MODE=memory` and `CRAWL_MODE=on_demand_memory` to disable persistent indexing and background crawling.
"# GENAI-2.0" 
