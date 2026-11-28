# PCCOE College Knowledge Assistant

A locally run PCCOE student assistant with a persistent Chroma vector index, a source-grounded chat API, and the existing PCCOE report-style React interface.

## Start the project

1. Install Python 3.11+ dependencies with `pip install -r requirements.txt` and JavaScript dependencies with `npm install`.
2. Copy `.env.example` to `.env`. With `LLM_PROVIDER=auto`, the app uses Gemini when `GEMINI_API_KEY` is set, otherwise Groq when `GROQ_API_KEY` is set, and otherwise a local extractive answerer. You can set `LLM_PROVIDER=gemini`, `groq`, or `mock` to explicitly select a provider.
3. The API automatically resumes an unfinished crawl at startup, or starts a refresh if the last complete crawl is older than `CRAWL_INTERVAL_HOURS` (24 hours by default). The existing local index remains available while crawling continues in the background. The in-app start/resume and stop controls do not require a token. `ADMIN_TOKEN` is reserved for protected administrative endpoints.
4. Start the API with `uvicorn app.main:app --reload --port 8000`.
5. In a second terminal, run `npm run dev`; open the Vite URL printed in that terminal.

Keep `.env` private. The API keys previously pasted in chat should be revoked and replaced; they are not included in this project.

### Windows quick start

After dependencies are installed, run `powershell -ExecutionPolicy Bypass -File .\start-project.ps1` from the project folder. The launcher selects free local ports, opens separate PowerShell windows for the API and frontend, configures the frontend proxy to that API, waits for both servers to respond, and prints the app URL. Use the printed URL if another project is already using the default ports. Leave both server windows open while using the app; closing them stops their respective server.

Add a private `GEMINI_API_KEY` or `GROQ_API_KEY` to `.env` for LLM-generated answers and cloud scanned-PDF OCR. Without a valid provider key, the app uses its no-key answer fallback and local OCR when available; the launcher reports when this fallback is active and never prints API keys. Starting the API resumes the saved crawl checkpoint; failures and pages disallowed by a site's `robots.txt` remain visible in crawler status and are not reported as successful.

## PCCOE source updates

The crawler is restricted to PCCOE Pune's main site and its official department, research, special-interest-group and i-MACE hosts. Unrelated institutions in the PCET group, including PCCOER, are excluded even when pages link to them. The host allowlist is applied to discovered links, sitemap entries and redirects; each allowed host's `robots.txt` remains authoritative.

Use the chat menu's **Start / resume PCCOE crawl** and **Stop PCCOE crawl** controls to manage an update; ordinary users do not need an admin token. Stop is cooperative: the current page finishes and the remaining queue is checkpointed. Partial or stopped crawls resume after an API restart, and starting a fresh pass also revisits configured seed URLs instead of retrying only recent failures.

On a fresh install, the API starts its first source crawl at startup. On later launches, it resumes any saved frontier or refreshes a complete index once it is older than `CRAWL_INTERVAL_HOURS`; no manual "do a proper crawl" step is needed. The crawler follows official `pccoepune.com` links and configured department seed URLs, includes PDFs, DOCX, PPTX, XLSX, CSV and JSON data, reads sitemap files, respects each host's `robots.txt`, follows redirects only when they stay on allowed PCCOE domains, and has a configurable page cap (`MAX_CRAWL_PAGES`, default 5,000 new pages per batch). A separate pending-URL capacity (`MAX_CRAWL_QUEUE_URLS`, default 50,000) keeps large sites/sitemaps bounded; if a sitemap exceeds that queue, it is revisited in subsequent batches rather than silently treated as fully consumed. When a batch reaches its page cap, the next batch starts automatically; the persisted frontier also resumes after an API restart. Non-text static assets such as images, stylesheets, and scripts are filtered from the crawl queue; linked documents, data files, and readable pages remain eligible. HTML extraction also reads JSON-LD and common application-state payloads, discovers linked data/document URLs embedded in page scripts, and fetches a bounded number of same-host data scripts on sparse or topic pages. Script records are normalized into searchable text before chunking. Transient network failures are retried up to two times during a run and remain eligible for a later scheduled/manual retry; this includes temporary DNS and OCR-provider quota/rate-limit failures. Large documents use a longer bounded read timeout. A detailed queue checkpoint and compact status report are persisted under `data/`; interrupted crawls resume on the next API startup. The status endpoint is `GET /api/scraper/status`; indexed-source inventory is paginated with `GET /api/sources?limit=500&offset=0`; host, department, and topic coverage is available with `GET /api/coverage`. On Windows, Chroma's native vector index defaults to `%LOCALAPPDATA%\\PCCOE-Knowledge-Assistant\\chroma` rather than a synced project folder; override this with `CHROMA_PATH` if needed. The audit endpoints read Chroma's local metadata in a read-only SQL snapshot for a quick full-index audit, with paginated Chroma API reads as a compatibility fallback when the local database schema changes; temporary index locks return a retryable service error instead of starting a potentially unbounded scan. Crawl status reports pending counts by host and file type, as well as robots exclusions and recent failures. Changed chunks are re-embedded; unchanged chunks are retained. A daily crawl is enabled by default (`CRAWL_INTERVAL_HOURS=24`; set to `0` to disable the scheduled/stale-index refresh).

XML feeds are also indexed when discovered within the allowed domains. HTML, Office, spreadsheet, and CSV table extraction carries column labels into each searchable row. Text-extracted PDF pages retain page metadata for page-level citations; OCR-derived content links to the source document, with page detail only when the extracted text provides it.

Seed URLs include official fee/calendar/exam pages, PCCOE's rules-and-regulations index and current B.Tech regulations PDF, central academic listings, syllabus indexes for Computer, IT, E&TC, Civil, Mechanical, AIML, First Year, MCA, and Computer Regional Language, plus selected current syllabus PDFs. These discovery pages and the core B.Tech admission, institute-level admission, against-CAP admission and cutoff pages are always queued, even when a local `SEED_URLS` setting is customized. Each seeded index page is crawled for its official linked documents; add another URL to `SEED_URLS` in `.env` when a PCCOE resource is not linked from crawlable pages. Coverage is bounded by the official domains in `ALLOWED_DOMAINS`, available links and sitemaps, host availability, the page cap, supported text/document formats, and each host's `robots.txt`. A capped crawl resumes its saved queue automatically; transient network failures are retried, while static assets are excluded from text indexing and are not retried as sources. A `partial` result reports failures or skipped items and must not be presented as complete coverage. A robots disallow is respected; ask the site owner for an export or permission if an important department host blocks crawling. The app cannot guarantee literally every PCCOE page or file is indexed, but persistent progress and per-host counts make uncovered areas visible rather than silently treating a partial crawl as complete.

The assistant assumes an unspecified college means PCCOE and only answers from indexed or live official PCCOE sources; it does not train a model on the college website or answer unrelated questions from general model knowledge. Hybrid retrieval and an optional model query planner resolve natural phrasing and follow-ups before answer composition. PCCOE-specific claims remain grounded in official sources with citations. The agent searches persistent Chroma vectors and SQLite FTS5 exact terms, expands matching official source pages, and asks the configured LLM to compose grounded answers. Conversation history resolves references but previous assistant answers are not factual evidence for PCCOE claims. Policy answers must identify the applicable program, regulation and date, distinguish documented thresholds, consequences and exceptions, and avoid treating one program's rule as universal. The most relevant source page is refreshed in the background on demand (with a five-minute per-URL cooldown). The refresh updates the index for later questions; the current answer is composed from the index as it was when the question was asked. If indexed evidence is weak, `LIVE_WEB_FALLBACK=true` uses Gemini Google Search grounding or Groq browser search to discover official PCCOE URLs, fetches and parses those pages/documents and a small number of query-relevant linked resources, indexes them, then reruns hybrid retrieval and grounded generation. The search model's generated text is never treated as evidence. HTML, JSON-LD, application-state JSON, structured JavaScript, PDFs, Office documents, CSV and JSON resources use the same index and answer flow. If live search is unavailable, the assistant falls back to indexed evidence or states what context is missing instead of turning adjacent material into an answer. Link-label-only snippets are excluded from answer text. Run `python -m app.evaluate` after indexing to create `data/evaluation_report.json`; it measures retrieval/source coverage, not factual correctness of generated responses. The evaluation skips the model query planner by default so it does not spend provider quota; add `--with-planner` to include it.

For short, ambiguous, or weakly matched questions, the configured planner can propose up to three focused rewrites while retaining the original query and explicit constraints. Rewrites only influence which indexed passages are retrieved; they are never supplied as answer evidence. Planner rewrites cannot introduce a program constraint that the user did not specify. If the evidence filter rejects retrieved candidates, the assistant can make one additional bounded planner-backed retrieval attempt before abstaining. When no provider is configured or planning fails, retrieval continues with the original and existing deterministic query forms.

Institution-level questions about offered courses or programs are routed to official program-listing pages rather than curriculum PDFs. Broad list requests expand matching pages across their indexed chunks and answer from extracted listing rows with citations; curriculum subjects are not treated as the college's program inventory. Completeness is limited to the relevant official listings present in the current index.

Questions asking where to find a resource prefer its relevant official landing page. Indexed documents are included only when the query provides enough program, semester/year, or topic scope to match them; older schedules are labeled historical rather than current. Extractive fallback answers are kept to relevant passage lines, and the response only returns source references whose citation markers appear in the answer.

Image-only PDFs with little or no extractable text use Gemini OCR and the configured Groq vision model (`GROQ_OCR_MODEL`, default `qwen/qwen3.8-27b`) as a fallback, then local RapidOCR if remote providers fail or are unconfigured. Large PDFs are split into bounded page batches rather than rejected based on total file size. An OCR failure is recorded as a crawl failure rather than silently treating the PDF as indexed, and a seeded faculty roster missing from the index is retried on resume. Model answers use valid provider keys from the local `.env`; keys stay on the API server and are never sent to the browser. API docs are at `http://127.0.0.1:8000/docs`. Protected administrative endpoints use the `X-Admin-Token` header.

## How answers are produced

```mermaid
flowchart LR
  Q[Question and conversation context] --> P[Language and intent query planning]
  P --> R[Hybrid retrieval: Chroma vectors plus SQLite FTS]
  R --> F[Score exact terms, meaning, department, date and source]
  F --> X[Refresh and parse the best matching official page]
  X --> W{Evidence sufficient?}
  W -->|Yes| G[LLM writes from retrieved evidence]
  W -->|No| L[Discover official PCCOE pages and linked documents]
  L --> P[Parse, index and rerun hybrid retrieval]
  P --> G
  G --> A[Readable answer with source cards]
  A --> C[Short official citations with PDF page links]
  S[Official PCCOE sites, PDFs and uploaded files] --> I[Crawler and document parser]
  I --> R
```

The language model does not train on, or memorize, the college website. It composes answers from retrieved evidence and can trigger dynamic source discovery when the indexed match is weak. The crawler remains PCCOE-domain scoped and respects each host's robots rules. Coverage depends on public links/sitemaps, host availability, provider search quotas and the configured crawl cap; the status and coverage endpoints report what has actually been indexed.

## Audit checkpoint

Historical retrieval evaluation on 2026-10-16 covered 104 English, Hindi, Hinglish and Marathi questions and found topic-relevant passages for 80 (77%). This was a retrieval-coverage proxy, not a factual-answer evaluation, and predates the current larger index and query-time refresh flow. Regenerate `data/evaluation_report.json` after the current crawl completes before using the historical score as a project metric.

The crawler respects robots.txt. If a PCCOE host blocks automated access, its pages are not scraped; query-time search can still discover accessible official pages elsewhere on PCCOE domains. Official 2026-27 fee PDFs are included as seeds.

Last recorded local health check reported the Gemini provider and 74,417 indexed chunks. Crawl status is persisted separately and may be partial; use `GET /api/scraper/status` and `GET /api/coverage` for the live counts. Model availability still depends on the keys and quotas in the server `.env`. API keys previously pasted in chat should be revoked and replaced.

## Maintenance commands

- `python -m app.evaluate_answers` scores the **answer text** against verified facts in `data/answer_bank.json`. Each item needs `must_include` groups (any spelling in a group counts) and optional `must_not_include` strings, filled from official pages after checking them. Items with no verified facts are reported as unscored and never counted as passes.

- `python -m app.store --rebuild-lexical` regenerates the SQLite FTS index from Chroma. Run it once after upgrading, because Hindi and Marathi terms were not indexed lexically before this change and incremental crawls do not rewrite unchanged chunks.
- `python -m app.evaluate` writes the retrieval-coverage report; `--with-planner` adds model-written queries.
- `requirements.txt` pins the versions this build was tested with. Upgrade deliberately and rerun the tests.

## Troubleshooting provider problems

- A log line `Grounded PCCOE answer generation failed; using extractive fallback` means the configured model call failed. The reason class (for example a rate-limit error) is in the same log line.
- A failed model-planning call is retried after 30 seconds rather than cached for the life of the process.
- Transient provider errors (timeouts, 5xx, connection drops) are retried up to twice with a total wait of at most six seconds. A 429 quota error is retried once for answers and not at all for query planning, which fails over to the other provider immediately.
- Page footers (campus address, phone, email) are indexed once per host as the source "Site footer" rather than repeated in every page.
- On Windows, DNS failures appear as `getaddrinfo failed`. These are retried in later crawls.
- Crawl status counters: `skipped` counts robots.txt exclusions only. Unsupported file types are reported under `unsupported`. Checkpoints written by earlier versions may still show the older combined count.
"# GENAI-2.0" 
