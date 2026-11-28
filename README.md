# PCCOE College Knowledge Assistant

A locally run PCCOE student assistant with source-grounded chat and query-time access to public PCCOE pages. Newly fetched pages are cached temporarily in memory rather than added to the persistent index.

## Start the project

1. Install Python 3.11+ dependencies with `pip install -r requirements.txt` and JavaScript dependencies with `npm install`.
2. Copy `.env.example` to `.env`. With `LLM_PROVIDER=auto`, the app uses Gemini when `GEMINI_API_KEY` is set, otherwise Groq when `GROQ_API_KEY` is set, and otherwise a local extractive answerer. You can set `LLM_PROVIDER=gemini`, `groq`, or `mock` to explicitly select a provider.
3. The default `CRAWL_MODE=on_demand_memory` does not start a full crawl or read/write crawl checkpoints. When indexed evidence is insufficient, the assistant can discover and fetch relevant public PCCOE sources for that question.
4. Start the API with `uvicorn app.main:app --reload --port 8000`.
5. In a second terminal, run `npm run dev`; open the Vite URL printed in that terminal.

Keep `.env` private. The API keys previously pasted in chat should be revoked and replaced; they are not included in this project.

### Windows quick start

After dependencies are installed, run `powershell -ExecutionPolicy Bypass -File .\start-project.ps1` from the project folder. The launcher selects free local ports, opens separate PowerShell windows for the API and frontend, configures the frontend proxy to that API, waits for both servers to respond, and prints the app URL. Use the printed URL if another project is already using the default ports. Leave both server windows open while using the app; closing them stops their respective server.

Add a private `GEMINI_API_KEY` or `GROQ_API_KEY` to `.env` for live source discovery, LLM-generated answers, and cloud scanned-PDF OCR. Without a provider key, the app cannot perform model-backed live discovery; it uses the existing local index and no-key answer fallback. Revoke and replace any API keys previously pasted in chat.

## PCCOE source updates

The crawler is restricted to PCCOE Pune's main site and its official department, research, special-interest-group and i-MACE hosts. Unrelated institutions in the PCET group, including PCCOER, are excluded even when pages link to them. The host allowlist is applied to discovered links, sitemap entries and redirects; each allowed host's `robots.txt` remains authoritative.

The default on-demand mode checks only public PCCOE Pune hosts and respects each host's `robots.txt`; it does not bypass login pages or fetch authenticated admin/ERP content. Live HTML, JSON/XML, PDF, Office, and CSV responses are parsed when supported, then held in a process-local cache for up to five minutes (maximum 64 source URLs and 8,192 text chunks). Cache entries expire, are evicted when full, and disappear when the API restarts. A cold live lookup may take longer than a cached follow-up and depends on provider search availability. No new live-page chunks or crawl checkpoints are written to disk in this mode. Any checkpoint left by an earlier run is ignored, not deleted.

The existing Chroma/SQLite library is left untouched and can still be searched; user-uploaded documents and conversation history continue to use their existing storage behavior. Set `CRAWL_MODE=persistent` only if you explicitly want the legacy full-site crawl and its on-disk checkpoints. The status endpoint is `GET /api/scraper/status`; indexed-source inventory is paginated with `GET /api/sources?limit=500&offset=0`; host, department, and topic coverage is available with `GET /api/coverage`. Audit endpoints inspect the existing local index. On Windows, Chroma defaults to `%LOCALAPPDATA%\\PCCOE-Knowledge-Assistant\\chroma`; override with `CHROMA_PATH` if needed.

On-demand parsing handles readable HTML, JSON/XML, PDFs, Office documents, and CSV when supported. PDF page metadata is retained for citations; OCR-derived text links to the source document, with page detail only when extraction provides it.

The configured seed list is retained for `CRAWL_MODE=persistent`, the opt-in legacy crawler. On-demand mode instead uses live search results and follows a small number of query-relevant official links. Coverage depends on provider results, allowed domains, host availability, supported document formats, and each host's `robots.txt`; it cannot guarantee that every PCCOE page or file is reachable. If a public host blocks automated access, ask the site owner for permission or an export.

The assistant assumes an unspecified college means PCCOE and grounds PCCOE-specific claims in official source passages with citations. It searches the existing persistent index and the temporary live-page cache. If indexed evidence is weak, `LIVE_WEB_FALLBACK=true` can use Gemini Search grounding or Groq browser search to discover official URLs, fetch and parse those sources, cache their chunks in memory, and rerun retrieval. Search-generated text is never treated as evidence. The cache is temporary and does not become part of Chroma or SQLite. If live search is unavailable or a source is blocked, the assistant uses available indexed evidence or explains what could not be verified. Conversation history resolves references but previous assistant answers are not factual evidence. Run `python -m app.evaluate` to measure retrieval/source coverage; it does not assess factual correctness of generated responses.

For short, ambiguous, or weakly matched questions, the configured planner can propose up to three focused rewrites while retaining the original query and explicit constraints. Rewrites only influence which stored or temporarily cached passages are retrieved; they are never supplied as answer evidence. Planner rewrites cannot introduce a program constraint that the user did not specify. If the evidence filter rejects retrieved candidates, the assistant can make one additional bounded planner-backed retrieval attempt before abstaining. When no provider is configured or planning fails, retrieval continues with the original and existing deterministic query forms.

Institution-level questions about offered courses or programs are routed to official program-listing pages rather than curriculum PDFs. Broad list requests expand matching stored or cached source chunks and answer from extracted listing rows with citations; curriculum subjects are not treated as the college's program inventory. Completeness is limited to relevant official listings that are reachable and extracted.

Questions asking where to find a resource prefer its relevant official landing page. Indexed documents are included only when the query provides enough program, semester/year, or topic scope to match them; older schedules are labeled historical rather than current. Extractive fallback answers are kept to relevant passage lines, and the response only returns source references whose citation markers appear in the answer.

Image-only PDFs with little or no extractable text use configured provider OCR, then local RapidOCR when available. Model answers and live discovery use provider keys from the local `.env`; keys stay on the API server and are never sent to the browser. API docs are at `http://127.0.0.1:8000/docs`. Protected administrative endpoints use the `X-Admin-Token` header.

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
  L --> P[Parse, memory-cache and rerun hybrid retrieval]
  P --> G
  G --> A[Readable answer with source cards]
  A --> C[Short official citations with PDF page links]
  S[Official PCCOE sites, PDFs and uploaded files] --> I[Crawler and document parser]
  I --> R
```

The language model does not train on, or memorize, the college website. It composes answers from retrieved evidence and can trigger dynamic source discovery when the indexed match is weak. Fetching remains limited to approved public PCCOE hosts and respects robots rules. Coverage depends on search results, host availability, supported formats, and robots permissions; the app cannot guarantee that every PCCOE page is reachable.

## Audit checkpoint

Historical retrieval evaluation on 2026-10-16 covered 104 English, Hindi, Hinglish and Marathi questions and found topic-relevant passages for 80 (77%). This was a retrieval-coverage proxy, not a factual-answer evaluation, and predates the current index and query-time flow. Run `python -m app.evaluate` against the existing local index for an updated index-only report; it does not measure uncached live sources.

The crawler respects robots.txt. If a PCCOE host blocks automated access, its pages are not scraped; query-time search can still discover accessible official pages elsewhere on PCCOE domains. Official 2026-27 fee PDFs are included as seeds.

The local Chroma index may contain data from previous persistent crawls; on-demand mode leaves it untouched. `GET /api/scraper/status` reports the temporary cache count, while `GET /api/coverage` describes the existing index. Model availability depends on valid keys and quotas in the private server `.env`.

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
- On Windows, DNS failures appear as `getaddrinfo failed`; live lookup may fail until DNS or the source host recovers.
- The default on-demand mode does not produce crawler progress counters or checkpoints. `CRAWL_MODE=persistent` restores the legacy crawler behavior.
"# GENAI-2.0" 
