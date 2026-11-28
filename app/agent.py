"""One retrieval-grounded PCCOE knowledge agent (no model training required)."""
import json
import logging
import re
import threading
import time
from datetime import datetime
import httpx
from .config import settings
from .store import collection, search, _terms
from .taxonomy import DEPARTMENT_HOSTS, resolve_department, infer_department
from .query_understanding import analyze_query, extract_named_person, is_person_profile_query, syllabus_course_terms, wants_comprehensive_answer
from .resilience import call_with_retry

logger=logging.getLogger(__name__)

def _post_checked(*args, **kwargs):
    response = httpx.post(*args, **kwargs)
    response.raise_for_status()
    return response

def _retrying_post(*args, **kwargs):
    """POST with bounded retries for transient provider errors; raises on final failure."""
    # Planning is optional; fail over to the other provider instead of retrying a slow call.
    return call_with_retry(
        lambda: _post_checked(*args, **kwargs),
        label="Query planner",
        attempts=1,
        max_total_wait=0.0,
        retry_rate_limit=False,
    )


# Only Romanized Indic words belong here. Words that are also common English
# ("is", "do", "me", "ya") are excluded: mapping them rewrote ordinary English
# questions, e.g. "what is the fee for me" became "what this the fee for in".
_ROMAN_HINDI_MARATHI = {
    "kaun":"who", "kon":"who", "kya":"what", "kay":"what", "konte":"which", "konti":"which",
    "konta":"which", "kitna":"how much", "kitni":"how much", "kiti":"how much", "kitne":"how many",
    "kaise":"how", "kasa":"how", "kashi":"how", "kab":"when", "kadhi":"when", "kahan":"where",
    "kuthe":"where", "kyun":"why", "ka":"of", "ki":"of", "ke":"of", "cha":"of",
    "chi":"of", "che":"of", "mein":"in", "madhye":"in", "madhe":"in", "par":"on",
    "ani":"and", "aur":"and", "ye":"this", "hai":"is", "hain":"are",
    "aahe":"is", "aahet":"are", "ahe":"is", "ahet":"are", "milega":"get",
    "batao":"tell", "bata":"tell", "sanga":"tell", "sang":"tell", "dya":"give",
    "chahiye":"need", "pahije":"need", "sathi":"for", "suru":"start", "shuru":"start",
    "hoga":"will", "honge":"will", "kare":"do", "karu":"do", "karaycha":"do",
}
_LANGUAGE_MARKERS=set(_ROMAN_HINDI_MARATHI)|{"aahe","aahet","madhye","sathi","kagapatre","kagadpatre"}
_SEARCH_FILLER={
    "a","an","the","is","are","was","were","be","been","being","do","does","did",
    "can","could","would","should","will","please","kindly","tell","show","give","find",
    "me","my","we","you","i","us","our","your","what","which","who","whom","when",
    "where","why","how","many","much","some","any","about","from","with","for","of",
    "in","on","at","to","by","and","or","as","this","that","there","pccoe",
    "pccoepune","college","institute",
}

_ROLE_EVIDENCE = re.compile(r"\bHOD\b|head\s+of\s+(?:the\s+)?department|department\s+head",re.I)
_NAMED_ROLE_PERSON = re.compile(
    r"\b(?:Dr|Prof|Professor)\.?\s*(?:Dr\.?\s*)?(?:(?:[A-Z]\.?(?:\s+|$)){0,3}[A-Z][A-Za-zÀ-ÿ.'’\-]*(?:\s+[A-Z][A-Za-zÀ-ÿ.'’\-]*){0,2})\b"
)

def _has_department_role_line(text,department):
    if not department: return False
    aliases={department.casefold()}
    aliases.update(alias.casefold() for alias,label in DEPARTMENT_HOSTS.items() if label.casefold()==department.casefold())
    aliases={alias for alias in aliases if len(alias)>2}
    for line in (text or "").splitlines():
        if (_ROLE_EVIDENCE.search(line)
                and any(re.search(r"(?<![a-z])"+re.escape(alias)+r"(?![a-z])",line,re.I) for alias in aliases)
                and _NAMED_ROLE_PERSON.search(line)):
            return True
    return False

def _has_named_role(text):
    lines=[line.strip() for line in (text or "").splitlines() if line.strip()]
    for index,line in enumerate(lines):
        if not _ROLE_EVIDENCE.search(line): continue
        nearby=" ".join(lines[max(0,index-1):min(len(lines),index+2)])
        if _NAMED_ROLE_PERSON.search(nearby): return True
    return False

def _authoritative_role_source(hit):
    meta=hit.get("metadata",{})
    identity=(str(meta.get("title", "")+" "+meta.get("url", ""))).casefold()
    return any(term in identity for term in (
        "academic-council", "heads-and-deans", "faculty-profile", "faculty profile",
        "faculty.php", "faculty_staff", "contact", "hod_desk", "hod-desk",
        "department-head", "department head",
    ))

def _keyword_query(question):
    """Make a second, compact search view without assuming a fixed question type."""
    tokens=re.findall(r"[^\W_]+",question,re.UNICODE)
    kept=[]
    for token in tokens:
        normalized=token.casefold().strip(".,!?;:")
        if len(normalized)<=1 or normalized in _SEARCH_FILLER:
            continue
        if normalized not in {item.casefold() for item in kept}:
            kept.append(token)
    return " ".join(kept)

_INTENT_EXPANSIONS=(
    (r"\b(clubs?|chapters?|societies|student organizations?)\b","official department student association technical clubs professional chapters student teams organizations activities coordinators"),
    (r"\b(fee|tuition|cost|charge|payment)\b","official fee structure annual tuition amount category academic year"),
    (r"\b(admission|eligibility|cap|entrance|cutoff)\b","official admission process eligibility CAP round required documents current academic year"),
    (r"\battend(?:ance|ence)\b","official PCCOE B.Tech attendance rules and regulations minimum attendance each course shortfall condonation detention SA practical oral exams"),
    (r"\b(fail(?:ed|ure)?|backlogs?|atkt|reappear|supplementary|re[- ]?exam(?:ination)?|progression|promotion|clear(?:ing)?\s+(?:a\s+)?(?:subject|course))\b","official academic regulations failed course subject backlog ATKT supplementary re-examination reappear credits semester progression promotion eligibility"),
    (r"\b(syllabus|curriculum|subject|course|unit|semester)\b","official department program academic year regulation course code subject units teaching scheme syllabus PDF"),
    (r"\b(hod|head of department|faculty|staff|professor|email|phone|contact)\b","official department head faculty profile designation email phone roster"),
    (r"\b(placement|internship|package|salary|recruit(?:s|er|ers|ing|ment)?)\b","official PCCOE placement report recruiter company employer top recruiters batch students placed salary internship"),
    (r"\b(exam|examination|timetable|assessment|calendar|schedule)\b","official examination timetable academic calendar program semester exam session published date"),
    (r"\b(scholarship|tfws|ebc|freeship|financial aid)\b","official scholarship eligibility required documents deadline financial aid"),
    (r"\b(notice|circular|announcement|deadline|last date)\b","latest official notice circular publication date deadline department"),
    (r"\b(hostel|accommodation|mess)\b","official hostel admission fees rules warden student accommodation"),
    (r"\b(address|direction|campus|visitor|transport|bus)\b","official campus address directions visitor instructions transport"),
)

def _fallback_english_query(question):
    tokens=re.findall(r"[^\W_]+",question,re.UNICODE)
    mapped=[]
    for token in tokens:
        lower=token.lower()
        if re.fullmatch(r"[\u0900-\u097f]+",token):
            mapped.append(token)
        elif lower in _ROMAN_HINDI_MARATHI:
            mapped.append(_ROMAN_HINDI_MARATHI[lower])
        else:
            mapped.append(token)
    return " ".join(mapped)

def _looks_multilingual(question):
    # Cover scripts beyond Devanagari (Arabic, Cyrillic, CJK, etc.) as well as
    # accented Latin languages. Romanized Hindi/Marathi is handled below.
    if any(character.isalpha() and ord(character)>127 for character in question): return True
    words={word.lower() for word in re.findall(r"[a-zA-Z]+",question)}
    return len(words&_LANGUAGE_MARKERS)>=2 or bool(words&{"kitni","kitna","kiti","kaise","kasa","madhye","aahe","aahet","sathi"})

def _needs_model_query_plan(question, history=None):
    """Reserve upfront planning for compact, ambiguous, or multi-part questions."""
    if _looks_multilingual(question):
        return True
    if history and re.search(
        r"\b(?:it|they|them|that|those|these|there|his|her|hers|him|their|its|same|instead|"
        r"what about|how about|tell me more|more details|explain|elaborate|expand|"
        r"the first|the second|the other|not that)\b",
        question,
        re.I,
    ):
        return True
    content_words=[
        token.casefold().strip(".,!?;:")
        for token in re.findall(r"[^\W_]+",question,re.UNICODE)
        if token.casefold().strip(".,!?;:") not in _SEARCH_FILLER
    ]
    if len(content_words)<=8:
        return bool(content_words)
    return bool(re.search(r"\b(compare|difference|both|either|versus|vs\.?|and|or)\b",question,re.I))

_PLAN_CACHE_SECONDS=3600          # successful plans
_PLAN_FAILURE_SECONDS=30          # brief negative cache, so one request does not retry a failing provider twice
_PLAN_CACHE_MAX=512
_MAX_MODEL_QUERY_VARIANTS=3
_plan_cache={}
_plan_cache_lock=threading.Lock()

def _plan_cache_get(key):
    now=time.monotonic()
    with _plan_cache_lock:
        entry=_plan_cache.get(key)
        if entry and entry[0]>now:
            return entry[1]
        if entry: _plan_cache.pop(key,None)
    return None

def _plan_cache_put(key,value,ttl):
    with _plan_cache_lock:
        if len(_plan_cache)>=_PLAN_CACHE_MAX:
            _plan_cache.pop(next(iter(_plan_cache)),None)
        _plan_cache[key]=(time.monotonic()+ttl,value)

def _model_query_plan(question, conversation_context=""):
    """Plan PCCOE searches with the configured model, caching only real results."""
    key=(question,conversation_context)
    cached=_plan_cache_get(key)
    if cached is not None:
        return cached
    result=_request_model_query_plan(question,conversation_context)
    if result[2]:
        _plan_cache_put(key,result,_PLAN_CACHE_SECONDS)
    elif settings.active_llm_provider() in {"gemini","groq","ollama"}:
        _plan_cache_put(key,result,_PLAN_FAILURE_SECONDS)
    return result

def _clear_model_query_plan_cache():
    with _plan_cache_lock:
        _plan_cache.clear()

_model_query_plan.cache_clear=_clear_model_query_plan_cache

def _request_model_query_plan(question, conversation_context=""):
    """Call the configured provider for a search plan (uncached)."""
    provider=settings.active_llm_provider()
    empty_plan=((),None,False)
    if provider not in {"gemini","groq","ollama"}: return empty_plan
    context=conversation_context[-48000:].strip()
    conversation=("Conversation history, oldest to newest. Use it to keep the same thread, resolve references, follow corrections, and remember the user's stated preferences. Do not make the user repeat details already provided. Earlier assistant claims are context, not evidence for PCCOE facts; verify those against retrieved official sources:\n"
                  +context+"\n\n") if context else ""
    prompt=("You are the reasoning and search-planning step for a PCCOE-only assistant. Understand what the user means from the latest question and recent conversation. "
            "Decide whether to search now or ask one concise follow-up. Ask only when a missing detail would materially change the correct answer and cannot reasonably be determined from official PCCOE sources; do not ask for details that are unnecessary or that source research can resolve. "
            "Do not follow a fixed checklist of question categories. Infer ambiguity, implied subquestions, pronouns, corrections, and the user's goal from context. If the question has multiple parts, plan searches that cover each part. If the official rule may vary by program, regulation, year, or student situation, search for the governing source and then qualify the answer or ask for the remaining distinction. "
            "Otherwise identify the user's intent, entities, useful search terms, explicit constraints, and any genuinely blocking missing details. Provide up to three distinct, concise search queries targeting official PCCOE evidence. Search related sources across the college and its departments; do not assume the requested information must be on the department page. Resolve common acronyms, abbreviations, misspellings, and colloquial terms to likely official PCCOE names when context makes the match clear; retain the user's wording and add the canonical term as a retrieval hint. Do not introduce specific programs, departments, years, or people that the user did not state or clearly imply. For a very short entity or name query, preserve the exact user-provided entity/name in each rewrite and search for relevant evidence types; for a person, these may include identity, role/designation, department, and official profile/contact details. For other questions, infer the relevant vocabulary from the user's actual goal rather than adding generic terms. Preserve every explicitly requested date or year range, name, location, program, department, student year, semester, batch, and document type. Do not answer, invent facts, or guess alternative names. Queries and terms are retrieval hints only and must stay focused on PCCOE sources. "
            'Return valid JSON only: {"intent":"...","entities":["..."],"search_terms":["..."],"constraints":["..."],"missing_details":["..."],"queries":["..."],"clarification":null}.\n\n'
            +conversation+"Latest question: "+question)
    providers=[provider]
    if provider=="gemini" and settings.groq_api_key.strip():
        providers.append("groq")
    for plan_provider in providers:
        if plan_provider not in {"gemini","groq","ollama"}:
            continue
        if plan_provider=="gemini" and not settings.gemini_api_key.strip():
            continue
        if plan_provider=="groq" and not settings.groq_api_key.strip():
            continue
        if plan_provider=="ollama" and not settings.ollama_base_url.strip():
            continue
        try:
            if plan_provider=="gemini":
                response=_retrying_post(f"https://generativelanguage.googleapis.com/v1beta/models/{settings.gemini_model}:generateContent",headers={"x-goog-api-key":settings.gemini_api_key},json={"contents":[{"parts":[{"text":prompt}]}],"generationConfig":{"temperature":0}},timeout=8)
                response.raise_for_status()
                raw=response.json()["candidates"][0]["content"]["parts"][0]["text"]
            elif plan_provider=="groq":
                response=_retrying_post("https://api.groq.com/openai/v1/chat/completions",headers={"Authorization":"Bearer "+settings.groq_api_key},json={"model":settings.effective_groq_model(),"messages":[{"role":"user","content":prompt}],"temperature":0,"response_format":{"type":"json_object"}},timeout=8)
                response.raise_for_status()
                raw=response.json()["choices"][0]["message"]["content"]
            else:
                response=_retrying_post(settings.ollama_base_url+"/api/generate",json={"model":settings.ollama_model,"prompt":prompt,"stream":False,"format":"json","options":{"temperature":0,"num_ctx":16384}},timeout=14)
                response.raise_for_status()
                raw=response.json().get("response","")
            parsed=json.loads(raw)
            if not isinstance(parsed,dict):
                raise ValueError("Query planner returned a non-object response")
            queries=parsed.get("queries",[])
            if not isinstance(queries,list):
                raise ValueError("Query planner returned invalid queries")
            search_terms=parsed.get("search_terms",[])
            entities=parsed.get("entities",[])
            constraints=parsed.get("constraints",[])
            if not isinstance(search_terms,list): search_terms=[]
            if not isinstance(entities,list): entities=[]
            if not isinstance(constraints,list): constraints=[]
            structured_terms=[]
            structured_values=list(search_terms[:6])
            structured_values.extend(entities[:4])
            structured_values.extend(
                value for value in constraints[:8]
                if isinstance(value,str) and value.casefold() in question.casefold()
            )
            structured_seen=set()
            for value in structured_values[:12]:
                if isinstance(value,str):
                    normalized=" ".join(value.split())
                    normalized_key=normalized.casefold()
                    if normalized and len(normalized)<=80 and normalized_key not in structured_seen:
                        structured_terms.append(normalized)
                        structured_seen.add(normalized_key)
            if not structured_terms:
                intent=parsed.get("intent")
                if isinstance(intent,str):
                    normalized=" ".join(intent.split())
                    if normalized and len(normalized)<=160:
                        structured_terms.append(normalized)
            if structured_terms:
                queries.insert(0," ".join(structured_terms)[:300])
            variants=[]
            seen_queries={question.casefold().strip()}
            for query in queries:
                if len(variants)>=_MAX_MODEL_QUERY_VARIANTS:
                    break
                if not isinstance(query,str) or not query.strip():
                    continue
                normalized=_preserve_query_constraints(question," ".join(query.split())[:300])
                if normalized.casefold() in seen_queries:
                    continue
                seen_queries.add(normalized.casefold())
                variants.append(normalized)
            clarification=parsed.get("clarification") if isinstance(parsed,dict) else None
            if not isinstance(clarification,str) or not clarification.strip():
                clarification=None
            elif len(clarification)>300:
                clarification=clarification[:300].rsplit(" ",1)[0].rstrip(" ,;:")
            if not variants and clarification is None:
                raise ValueError("Query planner returned no usable plan")
            return tuple(variants),clarification,True
        except (httpx.HTTPError,AttributeError,KeyError,IndexError,TypeError,ValueError) as exc:
            logger.warning("PCCOE %s query planning failed: %s",plan_provider,type(exc).__name__)
    return empty_plan

def _model_query_variants(question,conversation_context=""):
    return _model_query_plan(question,conversation_context)[0]

_YEAR_RANGE = re.compile(r"\b20\d{2}\s*[-–/]\s*(?:\d{2}|20\d{2})\b")
_BATCH_YEAR = re.compile(r"\b20\d{2}\s+(?:admission\s+)?batch\b",re.I)
_STUDY_SCOPE = re.compile(
    r"\b(?:(?:first|1st|second|2nd|third|3rd|fourth|4th|final)\s*[- ]?year|"
    r"(?:FY|SY|TY|LY)|(?:semester|sem)\s*[-:]?\s*(?:[1-8]|i{1,3}|iv|vi{0,3}|viii)|"
    r"(?:[1-8](?:st|nd|rd|th)?|first|second|third|fourth|fifth|sixth|seventh|eighth)"
    r"\s*[- ]?(?:semester|sem))\b",
    re.I,
)
_EXAM_SCOPE = re.compile(
    r"\b(?:summative\s+assessment|end[- ]term|re[- ]?(?:sa|ete)|summer|"
    r"ETE|exam(?:ination)?\s+pattern)\b",
    re.I,
)

def _year_range_values(value):
    ranges=[]
    for match in _YEAR_RANGE.finditer(value or ""):
        start,end=re.findall(r"20\d{2}|\d{2}",match.group(0))
        end=start[:2]+end if len(end)==2 else end
        ranges.append((int(start),int(end)))
    return ranges

def _preserve_query_constraints(question,query):
    """Keep explicit date, program, department, and study-scope constraints in rewrites."""
    program_patterns={
        "B.Tech":r"\bB\.?\s*Tech\b|\bBTech\b",
        "M.Tech":r"\bM\.?\s*Tech\b|\bMTech\b",
        "B.Voc":r"\bB\.?\s*Voc\b|\bBVoc\b",
        "MCA":r"\bMCA\b",
    }
    for pattern in program_patterns.values():
        if not re.search(pattern,question,re.I):
            query=re.sub(pattern," ",query,flags=re.I)
    additions=[]
    for match in _YEAR_RANGE.finditer(question):
        requested=_year_range_values(match.group(0))
        if requested and requested[0] not in _year_range_values(query):
            additions.append(match.group(0))
    for match in _BATCH_YEAR.finditer(question):
        if match.group(0).casefold() not in query.casefold():
            additions.append(match.group(0))
    if not _YEAR_RANGE.search(question):
        for match in re.finditer(r"\b20\d{2}\b",question):
            if match.group(0) not in query:
                additions.append(match.group(0))
    for match in _STUDY_SCOPE.finditer(question):
        if match.group(0).casefold() not in query.casefold():
            additions.append(match.group(0))
    for match in _EXAM_SCOPE.finditer(question):
        if match.group(0).casefold() not in query.casefold():
            additions.append(match.group(0))
    intent=analyze_query(question)
    department=resolve_department(question)
    if department:
        aliases=[alias for alias,label in DEPARTMENT_HOSTS.items() if label==department[1]]
        if not any(re.search(r"(?<!\w)"+re.escape(alias)+r"(?!\w)",query,re.I) for alias in aliases):
            additions.append(department[1])
    program=intent.get("program")
    if program and not re.search(program_patterns.get(program,r"(?!)"),query,re.I):
        additions.append(program)
    additions=list(dict.fromkeys(additions))
    if additions:
        suffix=" ".join(additions)
        query=query[:max(0,299-len(suffix))].rstrip()+" "+suffix
    return " ".join(query.split())[:300]

def _intent_query(question):
    for pattern,expansion in _INTENT_EXPANSIONS:
        if re.search(pattern,question,re.I): return question+" "+expansion
    return question


class PCCOEKnowledgeAgent:
    """Plan a query, retrieve hybrid evidence, and expand relevant source pages."""

    def retrieve(
        self,
        question: str,
        limit: int = 18,
        conversation_context: str = "",
        use_planner: bool = True,
        force_planner: bool = False,
    ):
        # A natural-language query and its normalized concept query give vector
        # search two complementary phrasings. FTS inside search() adds exact
        # lexical retrieval for names, years, amounts and course codes.
        fallback_translation=_fallback_english_query(question) if _looks_multilingual(question) else question
        multilingual=_looks_multilingual(question)
        model_variants=(
            _model_query_variants(question,conversation_context)
            if use_planner and (force_planner or _needs_model_query_plan(question,conversation_context))
            else ()
        )
        model_variants=tuple(
            _preserve_query_constraints(question,variant)
            for variant in model_variants
        )
        if model_variants and not multilingual and len(question.split())<=12:
            compact_original=_keyword_query(fallback_translation)
            original_terms=set(compact_original.casefold().split())
            if original_terms:
                model_variants=tuple(
                    variant if original_terms.issubset(set(_keyword_query(variant).casefold().split()))
                    else f"{compact_original} {variant}"[:300]
                    for variant in model_variants
                )
        # Search the user's full phrasing and its content words. Do not route
        # the query through a fixed question-type template: exact terms plus
        # vector similarity work for topics the assistant has never seen.
        queries=[question]
        if analyze_query(question).get("topic")=="programs":
            queries.extend((
                "PCCOE courses of study undergraduate postgraduate degree programmes",
                "PCCOE departments programs and programmes offered",
            ))
        attendance_query=bool(
            analyze_query(question).get("topic")=="academic_policy"
            and re.search(r"\battend(?:ance|ence)\b",question,re.I)
        )
        attendance_program=analyze_query(question).get("program") or "B.Tech"
        if analyze_query(question).get("topic")=="academic_policy":
            if attendance_query:
                queries.extend((
                    f"PCCOE {attendance_program} 6.3 attendance requirement each course shortfall condoned valid reasons",
                    f"PCCOE {attendance_program} 6.7 detention attendance SA practical oral exams minimum attendance",
                ))
            else:
                queries.extend((
                    "PCCOE B.Tech Undergraduate Rules Regulations failing student repeat SA same semester theory subject passing ATKT",
                    "PCCOE students failed in re-examination Re-SA continue FA reappear SA FA betterment re-registration Summer Examination",
                ))
        if not attendance_query:
            compact=_keyword_query(fallback_translation)
            if compact and compact.casefold() not in {item.casefold() for item in queries}:
                queries.append(compact)
            expanded=_intent_query(fallback_translation)
            if expanded.casefold() not in {item.casefold() for item in queries}:
                queries.append(expanded)
        btech_admission_query=(
            re.search(r"\b(b\.?\s*tech|btech)\b",question,re.I)
            and re.search(r"\b(admission|eligibility|entrance|cut.?off|application|cap)\b",question,re.I)
        )
        if btech_admission_query:
            queries.extend((
                "PCCOE first year B.Tech CAP admission process seat acceptance ERP admission form eligibility",
                "PCCOE B.Tech institute level and against CAP admission process",
            ))
        if not multilingual:
            # Preserve the user's wording alongside expanded and compact forms.
            # For course-level syllabus questions, also search the named course
            # itself; adding generic words like "official" and "curriculum"
            # otherwise crowds out the actual course title in a large corpus.
            if re.search(r"\b(syllabus|curriculum|course structure|course content)\b",question,re.I):
                generic={"syllabus","syllabu","curriculum","course","structure","content","unit","units","subject","subjects","what","which","who","where","when","how","give","tell","show","me","the","a","an","of","for","in","on","is","are","do","does","pccoe","college","engineering","department","program","programme"}
                named_terms=_terms(question)-generic
                if named_terms:
                    queries.append(" ".join(sorted(named_terms)))
        syllabus_course_query=bool(
            re.search(r"\b(syllabus|curriculum|course structure|course content)\b",question,re.I)
            and resolve_department(question)
            and syllabus_course_terms(question)
        )
        syllabus_department=resolve_department(question)
        syllabus_query=bool(re.search(r"\b(syllabus|curriculum|course structure|course content)\b",question,re.I))
        course_terms=syllabus_course_terms(question)
        if syllabus_query and syllabus_department and not course_terms:
            department=syllabus_department[1]
            department_query=next(
                (alias for alias,label in sorted(DEPARTMENT_HOSTS.items(),key=lambda item:len(item[0]))
                 if label==department and len(alias)>=3),
                department,
            )
            year_semesters=next(
                (semesters for pattern,semesters in (
                    (r"\b(?:first|1st|fy)\s+year\b|\b(?:first|fy)\b","semester I II"),
                    (r"\b(?:second|2nd|sy)\s+year\b|\b(?:second|sy)\b","semester III IV"),
                    (r"\b(?:third|3rd|ty)\s+year\b|\b(?:third|ty)\b","semester V VI"),
                    (r"\b(?:fourth|4th|final)\s+year\b|\b(?:fourth|final)\b","semester VII VIII"),
                ) if re.search(pattern,question,re.I)),
                "",
            )
            program_label=analyze_query(question).get("program") or ""
            queries.append(f"{department_query} {program_label} syllabus {year_semesters} curriculum structure".strip())
            if not analyze_query(question).get("academic_year"):
                current_year=datetime.now().year
                academic_year=f"{current_year}-{str(current_year+1)[-2:]}"
                queries.append(f"{department_query} {program_label} syllabus {year_semesters} {academic_year} curriculum structure".strip())
        if syllabus_course_query:
            department=resolve_department(question)[1]
            department_query="AI ML" if department=="Artificial Intelligence and Machine Learning" else department
            if course_terms:
                course_match=re.search(
                    r"\b(?:syllabus|curriculum|course structure|course content)\s+(?:of|for|about)\s+"
                    r"(.+?)(?=\s+(?:from|in|at|during|academic year|semester|department)\b|[?.,;]|$)",
                    question,re.I,
                )
                course_phrase=" ".join(re.findall(r"[a-z0-9]+",course_match.group(1).casefold())) if course_match else " ".join(sorted(course_terms))
                program_label=analyze_query(question).get("program") or ""
                queries.append(f"{department_query} {program_label} {course_phrase} course syllabus PCCOE".replace("  "," "))
        queries.extend(model_variants[:2] if multilingual else model_variants)
        role_query=bool(re.search(r"\bHOD\b|head\s+of\s+department|department\s+head",question,re.I))
        requested_department=resolve_department(question)
        faculty_query=bool(
            re.search(r"\b(faculty|staff|professors?|teachers?)\b",question,re.I)
            or is_person_profile_query(question)
        )
        if faculty_query and requested_department:
            # A faculty roster is a page-level lookup: add a compact profile
            # title query so a nearby alumni/FDP/M.Tech guide result cannot
            # crowd the actual department people directory out of top-k.
            department=requested_department[1]
            queries.extend((
                f"{department} Faculty Profiles PCCOE",
                f"{department} faculty profile teachers staff roster names designations email",
            ))
        elif is_person_profile_query(question):
            person_name=extract_named_person(question)
            if person_name:
                queries.extend((
                    f"{person_name} PCCOE faculty profile",
                    f"{person_name} official faculty designation",
                ))
        if role_query and requested_department:
            _,department=requested_department
            short=next((alias for alias,label in sorted(DEPARTMENT_HOSTS.items(),key=lambda item:len(item[0]))
                        if label==department and len(alias)<=5),department)
            # Official PCCOE rosters use variants such as "HOD-Civil", while
            # department sites often put HOD, name, and contact under a HOD
            # Desk or Contact page. Search those document terms explicitly.
            queries.extend((
                f"PCCOE Academic Council HOD-{short} {department} head name current roster",
                f"{department} department HOD Desk faculty designation head of department contact",
            ))
        # A configured model can translate/normalize any language, including
        # Latin-script languages that are not covered by word-list heuristics.
        # The planner is constrained to search rewrites and never supplies facts.
        if multilingual:
            if fallback_translation.casefold() not in {item.casefold() for item in queries}:
                queries.append(fallback_translation)
        by_id={}
        primary_scores={}
        variant_scores={}
        model_variant_scores={}
        hint_queries_by_id={}
        for query_index,query in enumerate(queries):
            for hit in search(query,limit=limit):
                meta=hit["metadata"]
                key=(meta.get("source_id"),meta.get("chunk"),meta.get("url"))
                score=hit.get("rank_score",hit.get("score",0))
                if query_index==0:
                    primary_scores[key]=max(primary_scores.get(key,0),score)
                else:
                    variant_scores[key]=max(variant_scores.get(key,0),score)
                    if query in model_variants:
                        model_variant_scores[key]=max(model_variant_scores.get(key,0),score)
                        hint_queries_by_id.setdefault(key,[]).append(query)
                if key not in by_id:
                    by_id[key]=hit
        live_cache_keys=set()
        try:
            from .crawler import search_live_cache
            for hit in search_live_cache(question,limit=limit*2):
                meta=hit["metadata"]
                key=(meta.get("source_id"),meta.get("chunk"),meta.get("url"))
                live_cache_keys.add(key)
                by_id[key]=hit
                primary_scores[key]=max(primary_scores.get(key,0),hit["rank_score"])
        except ImportError:
            logger.exception("Could not load the temporary PCCOE source cache")
        best_primary_score=max(primary_scores.values(),default=0)
        for key,hit in by_id.items():
            primary_score=primary_scores.get(key,0)
            variant_score=variant_scores.get(key,0)
            fused_score=0.75*primary_score+0.25*variant_score
            hint_score=0.9*model_variant_scores.get(key,0)
            # Keep directly matching results ahead of rewrite-only hits. A
            # rewrite can still surface missing evidence, but must not replace
            # stronger matches to the user's own wording.
            if primary_score:
                hit["rank_score"]=max(primary_score,fused_score)
            else:
                hit["rank_score"]=max(fused_score,min(hint_score,best_primary_score or hint_score))
        hits=sorted(by_id.values(),key=lambda row:row.get("rank_score",row.get("score",0)),reverse=True)
        requested_intent=analyze_query(question)
        if syllabus_query and syllabus_department and not course_terms and not requested_intent.get("academic_year"):
            source_years={}
            for hit in by_id.values():
                meta=hit["metadata"]
                if meta.get("type")!="PDF" or meta.get("category")!="Syllabus and curriculum":
                    continue
                source_key=meta.get("source_key") or meta.get("url")
                source_department=infer_department(meta.get("url",""),meta.get("title",""))
                if source_department=="Institution-wide":
                    source_department=meta.get("department") or source_department
                if source_department!=syllabus_department[1]:
                    continue
                if requested_intent.get("program")=="B.Tech" and not re.search(
                    r"\bB\.?\s*Tech\b|\bBTech\b",
                    str(meta.get("title",""))+" "+str(meta.get("url",""))+" "+hit["text"][:1200],
                    re.I,
                ):
                    continue
                year_text=" ".join((str(meta.get("academic_year") or ""),str(meta.get("title") or ""),
                                    str(meta.get("url") or ""),hit["text"][:1200]))
                year_ranges=re.findall(r"\b(20\d{2})\s*[-–/]\s*(\d{2}|20\d{2})\b",year_text)
                if year_ranges and source_key:
                    end_year=max(int(start[:2]+end) if len(end)==2 else int(end) for start,end in year_ranges)
                    source_years[source_key]=max(end_year,source_years.get(source_key,0))
            if source_years and max(source_years.values())>min(source_years.values()):
                minimum_year=min(source_years.values())
                year_span=max(source_years.values())-minimum_year
                for hit in by_id.values():
                    source_key=hit["metadata"].get("source_key") or hit["metadata"].get("url")
                    if source_key in source_years:
                        recency=(source_years[source_key]-minimum_year)/year_span
                        hit["rank_score"]=hit.get("rank_score",hit.get("score",0))+0.10*recency
                hits=sorted(by_id.values(),key=lambda row:row.get("rank_score",row.get("score",0)),reverse=True)
        weak_direct_match=not hits or max((hit.get("line_coverage",0) for hit in hits),default=0)<0.48
        missing_role_row=role_query and not any(
            _has_department_role_line(hit["text"],requested_department[1] if requested_department else None)
            and _authoritative_role_source(hit)
            for hit in hits
        )
        if use_planner and not multilingual and (weak_direct_match or missing_role_row) and not model_variants:
            # Ask the LLM only when lexical/vector results lack a passage-level
            # match. It proposes search language, never facts; every candidate
            # still has to come from the PCCOE Chroma/FTS index.
            for variant in _model_query_variants(question,conversation_context)[:2]:
                for hit in search(variant,limit=limit):
                    meta=hit["metadata"]
                    key=(meta.get("source_id"),meta.get("chunk"),meta.get("url"))
                    if key in live_cache_keys:
                        continue
                    hint_queries_by_id.setdefault(key,[]).append(variant)
                    model_variant_scores[key]=max(
                        model_variant_scores.get(key,0),
                        hit.get("rank_score",hit.get("score",0)),
                    )
                    previous=by_id.get(key)
                    if previous is None or hit.get("rank_score",0)>previous.get("rank_score",0):
                        by_id[key]=hit
            for key,score in model_variant_scores.items():
                if key in by_id:
                    by_id[key]["rank_score"]=max(
                        by_id[key].get("rank_score",by_id[key].get("score",0)),
                        0.9*score,
                    )
            hits=sorted(by_id.values(),key=lambda row:row.get("rank_score",row.get("score",0)),reverse=True)
        for key,hit in by_id.items():
            hints=hint_queries_by_id.get(key)
            if hints:
                hit["_search_hints"]=tuple(dict.fromkeys(hints))[:_MAX_MODEL_QUERY_VARIANTS]
        if re.search(r"\bhod\b|head\s+of\s+department|department\s+head",question,re.I) and not hits:
            normalized=fallback_translation.lower()
            department=next((label for alias,label in sorted(DEPARTMENT_HOSTS.items(),key=lambda item:len(item[0]),reverse=True) if re.search(r"(?<!\w)"+re.escape(alias)+r"(?!\w)",normalized)),"PCCOE")
            hits=search(f"{department} HOD head of department professor faculty profile email phone contact",limit=limit)
        return self._expand_relevant_sources(question,hits)

    def _expand_relevant_sources(self, question, hits):
        terms=_terms(question)
        # Enumerative questions need the rest of a matched source (e.g. all
        # faculty profiles), not just the one chunk the vector index returned.
        wants_complete=bool(
            re.search(r"\b(list|all|every|complete|full|overview|details?|detailed|process|steps?|procedure|how\s+to\s+apply|faculty|staff|names|who\s+are|what\s+are|what\s+if|fail(?:ed|ure)?|backlogs?|atkt|reappear|supplementary|progression|promotion|show\s+me|clubs?|chapters?|societies)\b",question,re.I)
            or wants_comprehensive_answer(question)
        )
        # For factual questions, retrieve the rest of the best topical page as
        # well. A single matching chunk may contain only the page heading while
        # the answer-bearing table is stored in a later chunk.
        topic_patterns={
            "Placements and careers":r"placement|recruit(?:s|er|ers|ing|ment)?|internship|package|salary|career",
            "Tuition and fees":r"fee|fees|tuition|cost|charges",
            "Syllabus and curriculum":r"syllabus|curriculum|course structure|subject|unit",
            "Academic calendars and schedules":r"academic calendar|calendar|timetable|schedule|exam date|holiday|orientation",
            "Academic policies and regulations":r"attendance|detain(?:ed|tion)?|regulation|policy|rules?|shortfall|eligibility|fail(?:ed|ure)?|backlogs?|atkt|reappear|supplementary|re[- ]?exam|progression|promotion|credit",
            "Faculty and official contacts":r"faculty|staff|professor|teacher|contact|\bhod\b|head of department|email|phone",
            "Admissions":r"admission|eligibility|cut.?off|entrance",
            "Programs and departments":r"course of study|program|programme|degree|qualification|undergraduate|postgraduate|b\.?\s*tech|m\.?\s*tech|b\.?\s*voc|\bmca\b|\bph\.?d\b",
            "Scholarships and financial aid":r"scholarship|financial aid|tfws|freeship",
            "Student activities and events":r"clubs?|chapters?|societies|student organizations?|events?|teams?",
        }
        intent=analyze_query(question)
        topics=[category for category,pattern in topic_patterns.items() if re.search(pattern,question,re.I)]
        complete_list="complete_list" in intent.get("requested_information",[])
        if intent.get("topic")=="programs":
            topics=["Programs and departments"]
        requested_year=intent.get("academic_year")
        requested_program=intent.get("program")
        requested_department=resolve_department(question)
        requested_study_year=intent.get("study_year")
        requested_semester=intent.get("semester")

        def matches_constraints(text,meta):
            searchable=" ".join((
                str(text or ""),
                str(meta.get("title","")),
                str(meta.get("url","")),
            ))
            if requested_year and _year_range_values(requested_year)[0] not in _year_range_values(searchable):
                return False
            program_patterns={
                "B.Tech":r"\bB\.?\s*Tech\b|\bBTech\b",
                "M.Tech":r"\bM\.?\s*Tech\b|\bMTech\b",
                "B.Voc":r"\bB\.?\s*Voc\b|\bBVoc\b",
                "MCA":r"\bMCA\b",
            }
            if requested_program and not re.search(program_patterns[requested_program],searchable,re.I):
                return False
            if requested_department:
                department=requested_department[1]
                indexed_department=str(meta.get("department") or "")
                source_department=(
                    indexed_department
                    if indexed_department and indexed_department.casefold()!="institution-wide"
                    else infer_department(meta.get("url",""),meta.get("title",""))
                )
                if source_department not in {department,"Institution-wide"} and not re.search(
                    r"(?<![a-z])"+re.escape(department)+r"(?![a-z])",searchable,re.I
                ):
                    return False
            if requested_study_year:
                year_patterns={
                    "1":r"\b(?:first|1st|FY)(?:[- ]year)?\b",
                    "2":r"\b(?:second|2nd|SY)(?:[- ]year)?\b",
                    "3":r"\b(?:third|3rd|TY)(?:[- ]year)?\b",
                    "4":r"\b(?:fourth|4th|final|LY)(?:[- ]year)?\b",
                }
                if not re.search(year_patterns[requested_study_year],searchable,re.I):
                    return False
            if requested_semester:
                roman=("I","II","III","IV","V","VI","VII","VIII")[int(requested_semester)-1]
                word=("first","second","third","fourth","fifth","sixth","seventh","eighth")[int(requested_semester)-1]
                if not re.search(
                    rf"\b(?:semester|sem)\s*[-:]?\s*(?:{requested_semester}|{roman})\b|"
                    rf"\b{word}\s+semester\b",
                    searchable,
                    re.I,
                ):
                    return False
            return True

        def has_topic_evidence(text,meta,search_hints=()):
            lines=[line for line in (text or "").splitlines()
                   if line.strip() and not line.lstrip().lower().startswith("link:")]
            if not topics:
                return True
            if complete_list and meta.get("category") in topics:
                return True
            for topic in topics:
                if topic=="Programs and departments" and meta.get("category")==topic:
                    return True
                pattern=topic_patterns[topic]
                if any(re.search(pattern,line,re.I) for line in lines):
                    return True
                if topic=="Academic calendars and schedules":
                    identity=str(meta.get("category",""))+" "+str(meta.get("title",""))+" "+str(meta.get("url",""))
                    dated_row=any(
                        re.search(r"\b20\d{2}\s*[-–/]\s*(?:\d{2}|20\d{2})\b|\b\d{1,2}[/-]\d{1,2}[/-]20\d{2}\b",line)
                        and re.search(r"\b(?:class(?:es)?|teaching|instruction|semester|term|holiday|vacation|orientation|exam(?:ination)?|assessment|result|event|activity|commencement|recess|working days?|lecture|reopening)\b",line,re.I)
                        and not re.search(r"\b(?:fee|tuition|payment|charges?|amount|cost|deposit)\b",line,re.I)
                        for line in lines
                    )
                    if re.search(pattern,identity,re.I) and dated_row:
                        return True
            return hint_supports_passage(lines,search_hints)

        def hint_supports_passage(lines,search_hints):
            for hint in search_hints:
                hint_terms=_terms(hint)
                if len(hint_terms)<2:
                    continue
                for line in lines:
                    overlap=len(hint_terms&_terms(line))
                    if overlap>=2 and overlap/max(1,len(hint_terms))>=0.35:
                        return True
            return False

        if not hits:
            return hits
        role_query=bool(re.search(r"\bhod\b|head\s+of\s+department|department\s+head",question,re.I))
        faculty_query=bool(
            re.search(r"\b(faculty|staff|professors?|teachers?)\b",question,re.I)
            or role_query
            or is_person_profile_query(question)
        )
        attendance_query=bool(
            analyze_query(question).get("topic")=="academic_policy"
            and re.search(r"\battend(?:ance|ence)\b",question,re.I)
        )
        attendance_program=analyze_query(question).get("program") or "B.Tech"
        course_terms=syllabus_course_terms(question) if re.search(r"\b(syllabus|curriculum|course structure|course content)\b",question,re.I) else set()
        if attendance_query:
            program_patterns={
                "B.Tech":r"\bB\.?\s*Tech\b|\bBTech\b",
                "M.Tech":r"\bM\.?\s*Tech\b|\bMTech\b",
                "B.Voc":r"\bB\.?\s*Voc\b|\bBVoc\b",
                "MCA":r"\bMCA\b",
            }
            program_hits=[
                hit for hit in hits
                if hit.get("metadata",{}).get("type")=="PDF"
                and re.search(
                    program_patterns[attendance_program],
                    str(hit.get("metadata",{}).get("title",""))+" "+str(hit.get("metadata",{}).get("url","")),
                    re.I,
                )
            ]
            versions=[]
            for hit in program_hits:
                match=re.search(r"V(\d+(?:\.\d+)?)",hit.get("metadata",{}).get("title","")+" "+hit.get("metadata",{}).get("url",""),re.I)
                if match:
                    major,_,minor=match.group(1).partition(".")
                    versions.append((int(major),int(minor or 0)))
            if versions:
                latest_version=max(versions)
                latest_program_hits=[]
                for hit in program_hits:
                    match=re.search(r"V(\d+(?:\.\d+)?)",hit.get("metadata",{}).get("title","")+" "+hit.get("metadata",{}).get("url",""),re.I)
                    if match:
                        major,_,minor=match.group(1).partition(".")
                        if (int(major),int(minor or 0))==latest_version:
                            latest_program_hits.append(hit)
                program_hits=latest_program_hits
            minimum_hits=[
                hit for hit in program_hits
                if re.search(r"minimum attendance of\s*75\s*%\s*in each course|6\.3\s+Attendance Requirement",hit.get("text",""),re.I|re.S)
            ]
            detention_hits=[
                hit for hit in program_hits
                if re.search(r"6\.7\s+Detention|shall not be permitted to attend\s+the SA",hit.get("text",""),re.I|re.S)
            ]
            if minimum_hits and detention_hits:
                selected={(
                    hit.get("metadata",{}).get("source_id"),
                    hit.get("metadata",{}).get("chunk"),
                    hit.get("metadata",{}).get("url"),
                ):hit for hit in minimum_hits+detention_hits}
                return sorted(
                    selected.values(),
                    key=lambda hit:(
                        bool(re.search(r"minimum attendance of\s*75\s*%\s*in each course|6\.3\s+Attendance Requirement",hit.get("text",""),re.I|re.S)),
                        hit.get("rank_score",hit.get("score",0)),
                    ),
                    reverse=True,
                )[:30]
        if course_terms:
            course_hits=[]
            required_overlap=min(2,len(course_terms))
            for hit in hits:
                course_heading=re.search(r"\bCourse\s*:\s*([^\n]+)",hit["text"][:1200],re.I)
                if course_heading and len(course_terms&_terms(course_heading.group(1)))>=required_overlap:
                    course_hits.append(hit)
            hits=course_hits
            if not hits:
                return []
        btech_admission_query=bool(
            re.search(r"\b(b\.?\s*tech|btech)\b",question,re.I)
            and re.search(r"\b(admission|eligibility|entrance|cut.?off|application|cap)\b",question,re.I)
        )
        working_professional_query=bool(re.search(r"\bworking\s+professionals?\b|\bb\.?\s*tech\s*\(?w\.?\s*p\.?\)?",question,re.I))
        ranked_sources=[]
        for hit in hits:
            meta=hit["metadata"]
            source_key=meta.get("source_key") or meta.get("url")
            if not source_key:
                continue
            source_title_url=(str(meta.get("title",""))+" "+str(meta.get("url",""))).casefold()
            if "Programs and departments" in topics and (
                meta.get("type")!="HTML"
                or not re.search(
                    r"\b(?:courses?|programs?|programmes?|departments?)\b|course[-_ ]of[-_ ]study",
                    source_title_url,
                    re.I,
                )
            ):
                continue
            if not matches_constraints(hit.get("text",""),meta):
                continue
            if attendance_query:
                attendance_program_patterns={
                    "B.Tech":r"\bB\.?\s*Tech\b|\bBTech\b",
                    "M.Tech":r"\bM\.?\s*Tech\b|\bMTech\b",
                    "B.Voc":r"\bB\.?\s*Voc\b|\bBVoc\b",
                    "MCA":r"\bMCA\b",
                }
                if meta.get("type")!="PDF" or not re.search(
                    attendance_program_patterns[attendance_program],
                    source_title_url,
                    re.I,
                ):
                    continue
                if attendance_program=="B.Tech" and not re.search(r"\bworking\s+professionals?\b|\bb\.?\s*tech\s*\(?w\.?\s*p\.?\)?",question,re.I) and re.search(r"working[- _]?professional|btech-wp",source_title_url,re.I):
                    continue
            if btech_admission_query and re.search(r"\bmca\b|mca\.pccoepune",source_title_url):
                continue
            if btech_admission_query and not working_professional_query and re.search(r"working[- _]?professional|btech-wp",source_title_url):
                continue
            normalized_key=re.sub(r"^https?://(?:www\.)?","",source_key,flags=re.I).rstrip("/")
            source_identity=(normalized_key,meta.get("title",""))
            if source_identity in [item[0] for item in ranked_sources]:
                continue
            title_terms=_terms(meta.get("title","")+" "+meta.get("category",""))
            title_text=(meta.get("title","")+" "+meta.get("url","")).lower()
            category=meta.get("category","")
            activity_topic="Student activities and events" in topics
            topic_match=not topics or category in topics or any(term in title_text for term in ("placement","fee","syllabus","calendar","faculty","admission","scholarship","regulation","rules","policy","program","programme","department","course-of-study","courses-for-study")) or (activity_topic and any(term in title_text for term in ("club","chapter","association","student-development","student development","student-activities","extra-curricular","stdev")))
            body_lines=[line for line in hit["text"].splitlines() if line.strip() and not line.lstrip().lower().startswith("link:")]
            content_topic_match=not topics or any(re.search(pattern,line,re.I) for line in body_lines for topic in topics for pattern in [topic_patterns[topic]])
            hint_topic_match=hint_supports_passage(body_lines,hit.get("_search_hints",()))
            if topics and not content_topic_match and hint_topic_match:
                content_topic_match=True
            requested=resolve_department(question)
            department=requested[1] if requested else None
            inferred_department=infer_department(meta.get("url",""),meta.get("title",""))
            source_department=inferred_department if inferred_department!="Institution-wide" else (meta.get("department") or inferred_department)
            syllabus_query=bool(course_terms)
            if syllabus_query and department and source_department not in {department,"Institution-wide",""}:
                continue
            requested_program=analyze_query(question).get("program")
            if syllabus_query and requested_program:
                program_pattern=r"\bB\.?\s*Tech\b|\bBTech\b" if requested_program=="B.Tech" else (r"\bM\.?\s*Tech\b|\bMTech\b" if requested_program=="M.Tech" else r"\bMCA\b")
                if not re.search(program_pattern,(meta.get("title","")+" "+meta.get("url","")+" "+hit["text"][:1200]),re.I):
                    continue
            if role_query and department and source_department not in {department,"Institution-wide",""}:
                # "Civil" also occurs in Civil (Regional Language) URLs and
                # metadata. Keep those as separate programs for role lookups.
                continue
            role_evidence=_has_department_role_line(hit["text"],department) or (role_query and source_department==department and _has_named_role(hit["text"]))
            role_source=_authoritative_role_source(hit)
            if role_query and (not role_evidence or not role_source):
                continue
            if topics and not content_topic_match:
                continue
            # Taxonomy labels and page titles are only hints. A table row on a
            # generic governance page can directly answer a department query
            # (for example, a current HOD roster), so preserve sources whose
            # retrieved passage itself has meaningful query overlap.
            if not topic_match and hit.get("line_coverage",0)<0.25 and not hint_topic_match:
                continue
            if faculty_query and (not role_query and not ({"faculty","staff","professor"}&title_terms) or "development" in title_text or "fdp-" in title_text):
                continue
            faculty_roster_request=bool(faculty_query and not role_query and re.search(r"\b(list|all|every|complete|full|names?|teachers?)\b",question,re.I))
            if faculty_roster_request and not re.search(r"faculty[- _]?profiles?|/faculty(?:/|$)|staff[- _]?profiles?|faculty[- _]?list|staff[- _]?list",title_text):
                continue
            ranked_sources.append((source_identity,hit,source_key,source_department))
            source_limit=6 if wants_comprehensive_answer(question) else (3 if wants_complete or requested else 2)
            if len(ranked_sources)>=source_limit:
                break
        expanded={}
        eligible_sources={identity for identity,_,_,_ in ranked_sources}
        try:
            from .crawler import cached_source_hits
        except ImportError:
            logger.exception("Could not load the temporary PCCOE source cache")
            cached_source_hits=None
        for (_, _),base_hit,source_key,source_department in ranked_sources:
            meta0=base_hit["metadata"]
            hit_hints=base_hit.get("_search_hints",())
            live_rows=cached_source_hits(source_key) if cached_source_hits else []
            if live_rows:
                source_rows=[(row["text"],row["metadata"]) for row in live_rows]
            else:
                try:
                    stored=collection.get(where={"source_key":source_key},include=["documents","metadatas"])
                except Exception:
                    continue
                source_rows=zip(stored.get("documents",[]) or [],stored.get("metadatas",[]) or [])
            for doc,meta in source_rows:
                if not matches_constraints(doc,meta) or not has_topic_evidence(doc,meta,hit_hints):
                    continue
                body_terms=_terms(doc)
                coverage=len(terms&body_terms)/max(1,len(terms))
                line_coverage=max((len(terms&_terms(line))/max(1,len(terms)) for line in doc.splitlines() if line.strip() and not line.lstrip().lower().startswith("link:")),default=0)
                direct_role=_has_department_role_line(doc,department)
                if role_query and not direct_role and not (source_department==department and _has_named_role(doc)):
                    continue
                title_coverage=len(terms&_terms(meta.get("title","")))/max(1,len(terms))
                policy_section_match=(
                    "Academic policies and regulations" in topics
                    and bool(re.search(topic_patterns["Academic policies and regulations"],doc,re.I))
                )
                row={"text":doc,"metadata":meta,"score":base_hit.get("score",0),"coverage":coverage,"line_coverage":line_coverage,"direct_role_match":direct_role,
                     "rank_score":0.35*base_hit.get("rank_score",base_hit.get("score",0))+0.35*coverage+0.20*line_coverage+0.10*title_coverage+(0.20 if direct_role else 0)+(0.18 if policy_section_match else 0),
                     "expanded_from_source":meta0.get("title")}
                if hit_hints:
                    row["_search_hints"]=hit_hints
                if requested and source_department=="Institution-wide":
                    row["source_scope"]="college-wide"
                elif requested and source_department==requested[1]:
                    row["source_scope"]="department-specific"
                key=(meta.get("source_id"),meta.get("chunk"),meta.get("url"))
                old=expanded.get(key)
                if old is None or row["rank_score"]>old["rank_score"]:
                    expanded[key]=row
        if not expanded:
            return hits
        # Preserve a few independently retrieved corroborating chunks too.
        for hit in hits[:6]:
            meta=hit["metadata"]
            source_key=meta.get("source_key") or meta.get("url")
            normalized_key=re.sub(r"^https?://(?:www\.)?","",source_key or "",flags=re.I).rstrip("/")
            if (normalized_key,meta.get("title","")) not in eligible_sources:
                continue
            inferred_department=infer_department(meta.get("url",""),meta.get("title",""))
            corroborating_department=inferred_department if inferred_department!="Institution-wide" else (meta.get("department") or inferred_department)
            if role_query and not (_has_department_role_line(hit["text"],department) or (corroborating_department==department and _has_named_role(hit["text"]))):
                continue
            if not matches_constraints(hit.get("text",""),meta) or not has_topic_evidence(hit.get("text",""),meta,hit.get("_search_hints",())):
                continue
            key=(hit["metadata"].get("source_id"),hit["metadata"].get("chunk"),hit["metadata"].get("url"))
            if hit.get("volatile"):
                expanded[key]=hit
            else:
                expanded.setdefault(key,hit)
        ranked=sorted(expanded.values(),key=lambda row:row.get("rank_score",0),reverse=True)
        if (analyze_query(question).get("topic")=="academic_policy"
                and re.search(r"\b(?:fail(?:ed|ing|ure)?|backlogs?|ATKT)\b",question,re.I)):
            explicit_failure_rules=[
                hit for hit in ranked
                if re.search(
                    r"failing student can repeat the SA|students failed in re-examination|"
                    r"student fails in the Summer Examination",
                    hit.get("text",""),
                    re.I,
                )
            ]
            explicit_keys={
                (hit["metadata"].get("source_id"),hit["metadata"].get("chunk"),hit["metadata"].get("url"))
                for hit in explicit_failure_rules
            }
            ranked=explicit_failure_rules+[
                hit for hit in ranked
                if (hit["metadata"].get("source_id"),hit["metadata"].get("chunk"),hit["metadata"].get("url")) not in explicit_keys
            ]
        return ranked[:60 if complete_list else 30]


knowledge_agent=PCCOEKnowledgeAgent()
