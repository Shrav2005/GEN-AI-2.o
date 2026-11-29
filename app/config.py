import os
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

_LOCAL_CHROMA_PATH = (
    str(Path(os.environ["LOCALAPPDATA"]) / "PCCOE-Knowledge-Assistant" / "chroma")
    if os.name == "nt" and os.environ.get("LOCALAPPDATA")
    else "./data/chroma"
)

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    environment: str = "development"
    jwt_secret_key: str = ""
    jwt_cookie_name: str = "pccoe_access_token"
    jwt_token_ttl_minutes: int = 720
    source_storage_mode: str = "persistent"
    # Automatically use a configured provider; retain the local extractive
    # answerer when the user has not added an API key.
    llm_provider: str = "auto"
    gemini_api_key: str = ""
    groq_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    groq_model: str = "openai/gpt-oss-120b"
    groq_ocr_model: str = "qwen/qwen3.8-27b"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    chroma_path: str = _LOCAL_CHROMA_PATH
    data_path: str = "./data"
    college_url: str = "https://www.pccoepune.com/"
    allowed_domains: str = "pccoepune.com"
    seed_urls: str = ",".join((
        "https://www.pccoepune.com/",
        "https://www.pccoepune.com/heads-and-deans.php",
        "https://www.pccoepune.com/pdf/nba-records/Faculty-List-2023-to-2026-Mech.pdf",
        "https://www.pccoepune.com/fee-structure.php",
        "https://www.pccoepune.com/pdf/fee-structure-2026-27/First-Year-ENGG-CAP-AY-2026-27.pdf",
        "https://www.pccoepune.com/pdf/fee-structure-2026-27/FY-Engineering-Fees-Structure-(A-CAP)-AY-2026-27.pdf",
        "https://www.pccoepune.com/pdf/fee-structure-2026-27/First-Year-IL-AY-2026-27.pdf",
        "https://www.pccoepune.com/pdf/fee-structure-2026-27/First-Year-NRI-AY-2026-27.pdf",
        "https://www.pccoepune.com/pdf/fee-structure-2026-27/First-Year-CIWGC-OCI-PIO-FNS-AY-2026-27.pdf",
        "https://www.pccoepune.com/pdf/fee-structure-2026-27/First-Year-SAARC-AY-2026-27.pdf",
        "https://www.pccoepune.com/pdf/fee-structure-2026-27/Direct-Second-Year-ENGG-CAP-AY-2026-27.pdf",
        "https://www.pccoepune.com/pdf/fee-structure-2026-27/First-Year-MTech-CAP-AY-2026-27.PDF",
        "https://www.pccoepune.com/pdf/fee-structure-2026-27/First-Year-MCA-CAP-AY-2026-27.pdf",
        "https://www.pccoepune.com/pdf/fee-structure-2026-27/Mtech-ACAP-Fees-Structure-For-AY-2026-2027.pdf",
        "https://www.pccoepune.com/pdf/fee-structure-2026-27/MCA-ACAP-Fees-Structure-For-AY-2026-2027.pdf",
        "https://www.pccoepune.com/academic-calendar.php",
        "https://www.pccoepune.com/timetable-examinations.php",
        "https://www.pccoepune.com/notice-circular.php",
        "https://www.pccoepune.com/syllabi.php",
        "https://www.pccoepune.com/deandesk.php",
        "https://www.pccoepune.com/courses-for-study.php",
        "https://www.pccoepune.com/nba-records.php",
        "https://www.pccoepune.com/pdf/nba-records/Faculty-List-2022-to-2026-Comp.pdf",
        "https://www.computer.pccoepune.com/", "https://computer.pccoepune.com/",
        "https://computer.pccoepune.com/syllabus",
        "https://computer.pccoepune.com/assets/pdf/TY-syllabus-26-27(Regulations2023).pdf",
        "https://it.pccoepune.com/", "https://entc.pccoepune.com/",
        "https://it.pccoepune.com/btechsyllabus",
        "https://compregional.pccoepune.com/", "https://civil.pccoepune.com/",
        "https://compregional.pccoepune.com/syllabus.php",
        "https://civil.pccoepune.com/pages/academics/curriculum-syllabus.php",
        "https://mechanical.pccoepune.com/", "https://aiml.pccoepune.com/",
        "https://mechanical.pccoepune.com/syllabus/UndergraduateProgram.php",
        "https://aiml.pccoepune.com/syllabus",
        "https://aiml.pccoepune.com/faculty-profile",
        "https://fe.pccoepune.com/", "https://mca.pccoepune.com/",
        "https://fe.pccoepune.com/syllabus.php",
        "https://www.pccoepune.com/bvoc/",
        "https://computer.pccoepune.com/faculty-profile",
        "https://computer.pccoepune.com/computer-hod",
        "https://computer.pccoepune.com/m-tech-faculty",
        "https://computer.pccoepune.com/professor-of-practice",
        "https://mechanical.pccoepune.com/pdf/ATAL-FDP-BROCHURE-AND-SCHEDULE.pdf",
        "https://computer.pccoepune.com/assets/pdf/TY%20Syllabus%202025-26%20%28Regulations%202023%29.pdf",
        "https://it.pccoepune.com/assets/pdf/BE_IT_2019_Course_Syllabus.pdf",
        "https://entc.pccoepune.com/syllabi.php",
        "https://compregional.pccoepune.com/syllabus.php",
        "https://fe.pccoepune.com/Academics/course.php",
        "https://mca.pccoepune.com/syllabus.php",
        "https://mca.pccoepune.com/fymca-calendar.php",
        "https://mca.pccoepune.com/symca-calendar.php",
        "https://mca.pccoepune.com/assets/pdf/syllabus/FYMCA%20Syllabus%20%28V1.0%29%20for%202024-2025%20%28Cycle-3%202024-2025%20Pattern%29.pdf",
        "https://mca.pccoepune.com/assets/pdf/syllabus/SYMCA%20Syllabus%20for%202025-2026%20%28Cycle-3%20Regulation%202024%20Batch24-26%29.pdf",
    ))
    # Keep update/admin routes disabled until the operator sets a private token.
    admin_token: str = ""
    confidence_threshold: float = 0.50
    live_web_fallback: bool = True
    crawl_mode: str = "persistent"
    runtime_source_cache_enabled: bool = True
    runtime_source_cache_ttl_minutes: int = 1
    runtime_source_cache_max_sources: int = 128
    runtime_source_cache_max_bytes: int = 52428800
    runtime_source_max_bytes: int = 16777216
    runtime_source_max_pages: int = 4
    runtime_source_max_concurrency: int = 2
    runtime_source_timeout_seconds: int = 30
    runtime_source_total_timeout_seconds: int = 60
    runtime_source_request_interval_seconds: float = 0.25
    max_crawl_pages: int = 5000
    max_crawl_queue_urls: int = 50000
    max_document_pages: int = 200
    max_ocr_pages: int = 40
    max_document_rows: int = 20000
    max_document_cells: int = 1000000
    crawl_interval_hours: int = 24
    frontend_origin: str = "http://localhost:5173"

    def active_llm_provider(self):
        configured=self.llm_provider.lower().strip()
        if configured not in {"", "auto"}:
            return configured
        if self.gemini_api_key.strip(): return "gemini"
        if self.groq_api_key.strip(): return "groq"
        return "mock"

    def effective_groq_model(self):
        # Older saved .env files may still select the retired Llama/Compound
        # models. GPT-OSS 120B is the supported Groq model used for fallback
        # generation and built-in browser search.
        configured=self.groq_model.strip()
        if configured.casefold() in {"llama-3.3-70b-versatile","groq/compound","groq/compound-mini"}:
            return "openai/gpt-oss-120b"
        return configured or "openai/gpt-oss-120b"

settings = Settings()
