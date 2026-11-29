"""Lightweight, explainable intent and entity extraction for PCCOE retrieval."""
import re
from datetime import date
from .taxonomy import DEPARTMENT_HOSTS, resolve_department, resolve_departments, extract_academic_year

_FEE_SUBTOPICS = (
    ("hostel_and_mess", r"\b(hostel|hostel fee|hostel charges|accommodation fee|residential charges|mess)\b|वसतिगृह|हॉस्टेल|हॉस्टेलचा"),
    ("hostel", r"\b(hostel|accommodation|residential)\b|वसतिगृह|हॉस्टेल|hostel\s+ki\s+fees?"),
    ("mess", r"\bmess\b|mess\s+(?:fee|fees|charge|charges)|खानावळ|मेस शुल्क"),
    ("examination", r"\b(exam|examination)\s+(?:fee|fees|charge|charges)\b|\b(?:fee|fees|charge|charges)\s+(?:for\s+)?(?:exam|examination)\b"),
    ("admission", r"\badmission\s+(?:fee|fees|charge|charges)\b|\b(?:fee|fees|charge|charges)\s+(?:for\s+)?admission\b"),
    ("transport", r"\b(transport|bus)\s+(?:fee|fees|charge|charges)\b|\b(?:fee|fees|charge|charges)\s+(?:for\s+)?(?:transport|bus)\b"),
    ("development", r"\bdevelopment\s+(?:fee|fees|charge|charges)\b"),
    ("deposit", r"\b(refundable\s+)?deposit\b|\bsecurity\s+deposit\b"),
    ("tuition", r"\b(tuition|tuition fee|college tuition|engineering tuition)\b"),
)
_FEE_WORDS = re.compile(r"\b(fee|fees|tuition|charges?|cost|amount|शुल्क|फी)\b|हॉस्टेल|वसतिगृह", re.I)
_SYLLABUS_LEVEL = re.compile(
    r"\b(?:fy|sy|ty|first|second|third|fourth|final|[1-4](?:st|nd|rd|th))\s+year\b|"
    r"\b(?:fy|sy|ty)\b|"
    r"\b(?:semester|sem)\s*(?:[1-8](?:st|nd|rd|th)?|[ivx]+)\b|"
    r"\b[1-8](?:st|nd|rd|th)\s*(?:semester|sem)\b",
    re.I,
)
_STUDY_YEAR = re.compile(
    r"\b(first|1st|second|2nd|third|3rd|fourth|4th|final)\s*[- ]?\s*year\b|"
    r"\b(FY|SY|TY|LY)\b",
    re.I,
)
_SEMESTER = re.compile(
    r"\b(?:semester|sem)\s*[-:]?\s*([1-8]|i{1,3}|iv|vi{0,3}|viii)\b|"
    r"\b(first|second|third|fourth|fifth|sixth|seventh|eighth)\s+semester\b|"
    r"\b([1-8])(?:st|nd|rd|th)\s*[- ]?(?:semester|sem)\b",
    re.I,
)
_PROGRAM_OFFERING_OBJECT = re.compile(r"\b(?:courses?|programs?|programmes?|degrees?|qualifications?)\b", re.I)
_PROGRAM_OFFERING_ACTION = re.compile(
    r"\b(?:offer(?:s|ed)?|provide(?:s|d)?|run(?:s|ning)?|available|study\s+at)\b",
    re.I,
)
_DOCUMENT_REQUIREMENT_REQUEST = re.compile(
    r"\b(?:documents?|paperwork|certificates?)\b.{0,50}\b(?:needed|required|list|checklist|submit|carry|upload|produce|prepare)\b|"
    r"\b(?:needed|required|list|checklist|submit|carry|upload|produce|prepare)\b.{0,50}\b(?:documents?|paperwork|certificates?)\b",
    re.I,
)
_NAMED_PERSON_QUERY = re.compile(
    r"\bwho\s+i(?:s)?\s+(?:(?:mr|mrs|ms|dr|prof(?:essor)?)\.?\s+)?"
    r"([A-Za-z][A-Za-z.'’\-]*(?:\s+[A-Za-z][A-Za-z.'’\-]*){1,3}?)"
    r"(?=\s*(?:[?!.,;:]|$)|\s+(?:and|can|could|please|tell|give|provide|share|"
    r"personal|persoal|profile|page|website|link)\b)",
    re.I,
)

def _is_program_offerings_query(question: str):
    """Distinguish institution-level offerings from subjects in a curriculum."""
    if not _PROGRAM_OFFERING_OBJECT.search(question):
        return False
    if _PROGRAM_OFFERING_ACTION.search(question):
        return True
    return bool(
        re.search(r"\b(?:what|which|list|show)\b", question, re.I)
        and re.search(r"\b(?:PCCOE|college|institute|university)\b", question, re.I)
        and not re.search(r"\b(?:syllabus|curriculum|subject|unit|semester)\b", question, re.I)
    )

def extract_named_person(question: str):
    """Extract a named person from a natural 'who is' question."""
    match=_NAMED_PERSON_QUERY.search(question or "")
    if not match:
        return None
    name=" ".join(match.group(1).split())
    if name.split()[0].casefold() in {
        "hod","head","director","dean","principal","professor","teacher","faculty",
    }:
        return None
    return name

def is_person_profile_query(question: str):
    """Treat questions about a named person as profile lookups."""
    return extract_named_person(question) is not None

def _is_enumerative_query(question: str):
    """Identify broad list requests expressed as a question, not only 'list all'."""
    return bool(re.search(
        r"\b(?:what|which|list|show)\b.{0,100}\b(?:offer(?:s|ed)?|provide(?:s|d)?|"
        r"available|include(?:s|d)?|consist(?:s|ed)?\s+of|feature(?:s|d)?)\b",
        question or "",
        re.I,
    ) or re.search(
        r"\b(?:what|which)\b.{0,80}\b(?:companies|employers|recruiters|firms|organizations|"
        r"services|facilities|clubs|chapters|scholarships|documents|requirements|subjects|"
        r"courses|departments|events|internships|opportunities|options)\b",
        question or "",
        re.I,
    ))

def _academic_scope(question: str):
    year_match=_STUDY_YEAR.search(question)
    year_values={"first":"1","1st":"1","fy":"1","second":"2","2nd":"2","sy":"2",
                 "third":"3","3rd":"3","ty":"3","fourth":"4","4th":"4","ly":"4","final":"4"}
    year_token=next((group for group in year_match.groups() if group),None) if year_match else None
    study_year=year_values.get(year_token.casefold()) if year_token else None
    semester_match=_SEMESTER.search(question)
    semester_values={
        "1":"1","i":"1","first":"1","2":"2","ii":"2","second":"2",
        "3":"3","iii":"3","third":"3","4":"4","iv":"4","fourth":"4",
        "5":"5","v":"5","fifth":"5","6":"6","vi":"6","sixth":"6",
        "7":"7","vii":"7","seventh":"7","8":"8","viii":"8","eighth":"8",
    }
    semester_token=next((group for group in semester_match.groups() if group),None) if semester_match else None
    semester=semester_values.get(semester_token.casefold()) if semester_token else None
    return study_year,semester

def _program_label(question: str):
    matches=list(re.finditer(r"\b(b\.?\s*tech|btech|m\.?\s*tech|mtech|b\.?\s*voc|bvoc|mca)\b",question,re.I))
    positive=[]
    for match in matches:
        before=question[max(0,match.start()-40):match.start()]
        if not re.search(r"\bnot\b(?:\s+[\w.&/-]+){0,3}\s*$",before,re.I):
            positive.append(match)
    if positive:
        selected=positive[-1].group(0).casefold()
        if selected=="mca": return "MCA"
        if "voc" in selected: return "B.Voc"
        return "M.Tech" if selected.startswith("m") else "B.Tech"
    engineering_syllabus=(
        re.search(r"\bengineering\b",question,re.I)
        and re.search(r"\b(syllabus|curriculum|course structure|course outline|course content)\b",question,re.I)
        and _SYLLABUS_LEVEL.search(question)
    )
    engineering_course_context=(
        re.search(r"\bengineering\b",question,re.I)
        and re.search(r"\b(syllabus|curriculum|course structure|course outline|course content)\b",question,re.I)
        and syllabus_course_terms(question)
    )
    return "B.Tech" if engineering_syllabus or engineering_course_context else None

def detect_fee_subtopic(question: str):
    value=question.lower()
    for name,pattern in _FEE_SUBTOPICS:
        if re.search(pattern,value,re.I):
            if name=="hostel_and_mess":
                # Hostel costs and mess charges are separate rows in the source.
                if re.search(r"\bhostel\b|वसतिगृह|हॉस्टेल",value,re.I) and re.search(r"\bmess\b|मेस",value,re.I):
                    return "hostel_and_mess"
                return "hostel" if re.search(r"\bhostel\b|वसतिगृह|हॉस्टेल",value,re.I) else "mess"
            return name
    if _FEE_WORDS.search(value): return "generic_fee"
    return None

def is_fee_category_breakdown_query(question: str):
    """Identify explicit category requests and broad fee questions needing an overview."""
    subtopic=detect_fee_subtopic(question)
    if not subtopic:
        return False
    explicit_category_request=re.search(
        r"\bcategory[-\s]?wise\b|\bfee[s]?\s+by\s+categor(?:y|ies)\b|"
        r"\badmission categor(?:y|ies)\b|\ball categor(?:y|ies)\b",
        question or "",
        re.I,
    )
    return bool(explicit_category_request or subtopic=="generic_fee")

def analyze_query(question: str):
    """Produce an auditable query plan; it never supplies factual answers."""
    scope_clarifications=re.findall(
        r"(?m)^\s*Scope clarification:\s*(.+?)\s*$",
        question or "",
    )
    latest_scope=scope_clarifications[-1] if scope_clarifications else ""
    department=next(
        (
            resolved for scope in reversed(scope_clarifications)
            if (resolved:=resolve_department(scope))
        ),
        None,
    ) or resolve_department(question)
    subtopic=detect_fee_subtopic(question)
    fee_related=subtopic is not None
    topic="fees" if fee_related else None
    if not topic:
        if re.search(r"\b(admission|eligibility|entrance|cut.?off|application|cap round)\b",question,re.I): topic="admissions"
        elif re.search(r"\b(syllabus|curriculum|course structure|course content)\b",question,re.I): topic="syllabus"
        elif _is_program_offerings_query(question): topic="programs"
        elif re.search(r"\b(attend(?:ance|ence)|shortfall|detain(?:ed|tion)?|fail(?:ed|ure)?|backlogs?|atkt|reappear|supplementary|re[- ]?exam(?:ination)?|progression|promotion|clear(?:ing)?\s+(?:a\s+)?(?:subject|course))\b",question,re.I): topic="academic_policy"
        elif (re.search(r"\b(hod|head of department|faculty|staff|professor)\b",question,re.I)
              or is_person_profile_query(question)): topic="faculty"
        elif re.search(r"\b(placement|placements|package|recruit(?:s|er|ers|ing|ment)?|internship)\b",question,re.I): topic="placements"
        elif re.search(r"\b(calendar|timetable|time\s*table|schedule)\b",question,re.I): topic="schedules"
        elif re.search(r"\b(exam|examination|assessment|pattern)\b",question,re.I): topic="exams"
        elif re.search(r"\b(clubs?|chapters?|societies|student organizations?)\b",question,re.I): topic="activities"
    requested=[]
    if fee_related:
        requested=["amount","fee_breakdown"]
        if is_fee_category_breakdown_query(question):
            requested.append("complete_list")
    elif re.search(r"\b(list|all|every|who are|names)\b",question,re.I) or topic=="programs" or _is_enumerative_query(question): requested=["complete_list"]
    elif topic: requested=["direct_answer"]
    program=(_program_label(latest_scope) if latest_scope else None) or _program_label(question)
    study_year,semester=_academic_scope(question)
    for scope in reversed(scope_clarifications):
        scope_study_year,scope_semester=_academic_scope(scope)
        if scope_study_year:
            study_year=scope_study_year
            break
    for scope in reversed(scope_clarifications):
        _,scope_semester=_academic_scope(scope)
        if scope_semester:
            semester=scope_semester
            break
    entities=["PCCOE"] if re.search(r"pccoe|pccoepune|college",question,re.I) else []
    if department: entities.append(department[1])
    if program: entities.append(program)
    if subtopic and subtopic not in {"generic_fee","tuition"}: entities.append(subtopic)
    return {
        "normalized_question":" ".join(question.split()),
        "topic":topic,
        "subtopic":subtopic,
        "entities":list(dict.fromkeys(entities)),
        "department":department[1] if department else None,
        "program":program,
        "academic_year":extract_academic_year(question),
        "study_year":study_year,
        "semester":semester,
        "requested_information":requested,
        "required_evidence_type":"official_fee_source" if fee_related else ("official_pccoe_source" if topic else "general_or_clarify"),
    }

def resolve_relative_admission_year(question: str, today=None):
    """Resolve relative year wording to the last completed PCCOE admission cycle."""
    explicit_year = extract_academic_year(question or "")
    if explicit_year:
        return explicit_year
    if not re.search(
        r"\b(?:last|previous|prior)\s+(?:(?:calendar|academic|admission|admissions)\s+)?year\b",
        question or "",
        re.I,
    ):
        return None
    today = today or date.today()
    current_cycle_end = today.year if today.month >= 7 else today.year - 1
    return f"{current_cycle_end - 1}-{current_cycle_end}"

def is_document_requirement_query(question: str):
    return bool(_DOCUMENT_REQUIREMENT_REQUEST.search(question or ""))

def document_requirement_followup(question: str, history):
    """Resolve an unscoped document checklist request from the latest user topic."""
    if not is_document_requirement_query(question) or analyze_query(question).get("topic"):
        return None
    user_turns=[
        row.get("content","").strip()
        for row in reversed(history or [])
        if row.get("role")=="user" and row.get("content")
    ]
    process_pattern=re.compile(
        r"\b(?:admission|admissions|cap round|apply(?:ing|ication)?|application form|"
        r"bonafide|bona fide|certificate|scholarship|freeship|tfws|hostel|"
        r"exam(?:ination)? registration|exam form|revaluation|transcript|"
        r"migration|transfer certificate|leaving certificate|internship|"
        r"placement|training|library membership|identity card|id card)\b",
        re.I,
    )
    latest_user=user_turns[0] if user_turns else ""
    process_turn=latest_user if process_pattern.search(latest_user) else ""
    scope_reply=bool(re.fullmatch(
        r"\s*(?:b\.?\s*tech|btech|m\.?\s*tech|mtech|mca|b\.?\s*voc|"
        r"first year|second year|direct second year|international|"
        r"against cap|cap|[a-z][a-z -]{1,35} engineering)\s*[.!?]*\s*",
        latest_user,
        re.I,
    ))
    if not process_turn and scope_reply:
        process_turn=next(
            (turn for turn in user_turns[1:3] if process_pattern.search(turn)),
            "",
        )
    if not process_turn:
        return None
    process_topic=analyze_query(process_turn).get("topic")
    if not process_topic and not re.search(
        r"\b(?:bonafide|bona fide|certificate|exam(?:ination)? registration|"
        r"exam form|transcript|migration|identity card|id card)\b",
        process_turn,
        re.I,
    ):
        return None
    context=process_turn
    for turn in user_turns:
        if turn==process_turn:
            break
        if re.search(r"\b(?:b\.?\s*tech|m\.?\s*tech|mca|b\.?\s*voc|"
                     r"first year|second year|direct second year|international)\b",turn,re.I):
            context+="\nScope clarification: "+turn
    return context+"\nFollow-up: "+question

def wants_comprehensive_answer(question: str):
    """Detect explicit requests for a broad, evidence-backed overview."""
    return bool(re.search(
        r"\b(?:all|everything|complete|comprehensive|overview|summary|summari[sz]e|"
        r"detailed overview|in detail|full (?:list|details|overview)|tell me about|"
        r"what are (?:all|the) .{0,40} details?)\b",
        question or "",
        re.I,
    ) or _is_enumerative_query(question or "")
        or _is_program_offerings_query(question or "")
        or is_fee_category_breakdown_query(question or ""))

def syllabus_course_terms(question: str):
    """Return the named course phrase, excluding degree and department scope."""
    named_course=re.search(
        r"\b(?:syllabus|curriculum|course structure|course content)\s+(?:of|for|about)\s+"
        r"(.+?)(?=\s+(?:from|in|at|during|academic year|semester|department|program|programme|for)\b|[?.,;]|$)",
        question,re.I,
    )
    if named_course:
        phrase=named_course.group(1)
        phrase=re.sub(r"\b(?:b\.?\s*tech|btech|m\.?\s*tech|mtech|mca)\b"," ",phrase,flags=re.I)
        for _,department_label in resolve_departments(question):
            for alias,label in DEPARTMENT_HOSTS.items():
                if label==department_label:
                    phrase=re.sub(r"(?<!\w)"+re.escape(alias)+r"(?!\w)"," ",phrase,flags=re.I)
        terms=set(re.findall(r"[a-z0-9]+",phrase.casefold()))
        terms-={"pccoe","college","engineering","department","program","programme","course","syllabus","curriculum","structure","content","subject","unit","units","year","semester","sem","first","second","third","fourth","final","1st","2nd","3rd","4th","ai","ml","and","compare","comparison","overlap","overlapping","differ","difference","differences","specialization","specializations","specialize","current","between","versus","vs"}
    else:
        stop_words={
            "a","an","the","is","are","of","for","from","in","at","about","during","and","or",
            "what","which","give","tell","show","me","pccoe","college","syllabus","syllabu","curriculum",
            "course","structure","content","units","unit","subject","subjects","program","programme",
            "department","semester","year","academic","b","btech","tech","m","mtech","mca","cse",
            "scope","clarification","not","want","specifically","first","second","third","fourth","final",
            "fy","sy","ty","sem","compare","comparison","overlap","overlapping","differ","difference","differences","specialization","specializations","specialize","current","between","versus","vs","semesterwise",
        }
        terms=set(re.findall(r"[a-z0-9]+",question.casefold()))-stop_words
        for _,department_label in resolve_departments(question):
            department_terms=set(re.findall(r"[a-z0-9]+",department_label.casefold()))
            for alias,label in DEPARTMENT_HOSTS.items():
                if label==department_label:
                    department_terms.update(re.findall(r"[a-z0-9]+",alias.casefold()))
            terms-=department_terms
        terms-={"ai","ml","and","the","of","what","how","does","do","by"}
    return terms

def clarify_if_underspecified(question: str, contextual_question: str = ""):
    """Ask for missing scope only when the current turn/context cannot resolve it."""
    value=" ".join((contextual_question or question).lower().split())
    intent=analyze_query(value)
    if is_document_requirement_query(value) and not intent.get("topic"):
        return "Which PCCOE process do you need the document list for—for example, B.Tech admission, scholarships, hostel admission, or exam registration?"
    cutoff_query=bool(re.search(r"\b(cut.?off|cutoff|closing rank|percentile)\b",value,re.I))
    if (intent.get("topic")=="admissions" and not intent.get("program")
            and not cutoff_query
            and not re.search(r"\b(international|working professionals?|direct second year|lateral entry)\b",value,re.I)):
        return "Which PCCOE admission route do you mean—B.Tech first year through CAP, direct second year/against CAP, B.Tech for working professionals, M.Tech, MCA, or international admissions?"
    department=intent.get("department")
    # A request for a named program's annual fee has enough scope to search the
    # latest official fee schedule. The answerer labels the academic year and
    # approval status, so asking the user to choose a category first is needless.
    annual_program_fee=(intent.get("program") is not None
                        and re.search(r"\b(per\s+year|yearly|annual(?:ly)?|each\s+year)\b",value,re.I))
    syllabus_level=bool(_SYLLABUS_LEVEL.search(value))
    broad_syllabus=bool(
        intent.get("topic")=="syllabus"
        and not syllabus_course_terms(value)
        and not re.search(r"\b(?:all|every|complete|entire)\s+(?:years?|program(?:me)?|curriculum)\b",value,re.I)
    )
    if broad_syllabus:
        missing=[]
        if not department: missing.append("department")
        if not intent.get("program"): missing.append("program (B.Tech, M.Tech, or MCA)")
        if not syllabus_level: missing.append("year/semester")
        if missing:
            if len(missing)==3:
                return "Which PCCOE department, program (B.Tech, M.Tech, or MCA), and year/semester should I use for the syllabus?"
            if len(missing)==2:
                return f"Which {missing[0]} and {missing[1]} should I use for the syllabus?"
            return f"Which {missing[0]} should I use for the syllabus?"
    if re.fullmatch(r"(?:pccoe\s+)?(?:syllabus|curriculum|course structure)\??",value):
        return "Which department or program, year, and academic regulation should I use for the syllabus?"
    if re.fullmatch(r"(?:pccoe\s+)?(?:hod|head of department)\??",value):
        return "Which PCCOE department’s HOD are you asking about?"
    if re.fullmatch(r"(?:pccoe\s+)?(?:exam dates?|exam timetable|when are exams)\??",value):
        return "Which program/year and semester should I check for exam dates?"
    return None

def scope_clarification_followup(question: str, history):
    """Attach a short program/department reply to the question that requested it."""
    if len(question.split()) > 8 or not history:
        return None
    user_turns=[row.get("content","") for row in history if row.get("role")=="user" and row.get("content")]
    assistant_turns=[row.get("content","") for row in history if row.get("role")=="assistant" and row.get("content")]
    if not user_turns or not assistant_turns:
        return None
    adds_scope=bool(
        resolve_department(question)
        or re.search(r"\b(?:b\.?\s*tech|m\.?\s*tech|mca|b\.?\s*voc|first year|fy|direct second year|lateral entry)\b",question,re.I)
        or re.search(r"\b20\d{2}\s*[-–/]\s*(?:\d{2}|20\d{2})\b",question)
        or _SYLLABUS_LEVEL.search(question)
    )
    scope_only_reply=bool(
        adds_scope
        and not analyze_query(question).get("topic")
        and not is_document_requirement_query(question)
    )
    invited_scope=bool(re.search(
        r"(?:which\s+(?:pccoe\s+)?(?:department|program|programme|year|semester|course|(?:admission\s+)?route)|"
        r"if\s+you(?:\s+are|'re)?\s+interested\s+in\s+(?:a\s+)?(?:program|programme)|"
        r"(?:tell|share|provide|specify|request).{0,80}(?:program|programme|department|year|semester|course))",
        assistant_turns[-1],re.I,
    ))
    rejected_scope=bool(re.search(
        r"\bnot\b.{0,40}\b(?:b\.?\s*tech|m\.?\s*tech|mca)\b",
        question,re.I,
    ))
    corrects_prior_answer=bool(
        rejected_scope
        and analyze_query(user_turns[-1]).get("topic")
        and re.search(r"\b(?:b\.?\s*tech|m\.?\s*tech|mca)\b",assistant_turns[-1],re.I)
    )
    if not adds_scope or not (invited_scope or corrects_prior_answer or scope_only_reply):
        return None
    if invited_scope:
        prompt_pattern=re.compile(
            r"(?:which|what)\b.{0,140}\b(?:department|program|programme|year|semester|batch|course|fee)|"
            r"\b(?:specify|provide|share)\b.{0,140}\b(?:department|program|programme|year|semester|batch|course|fee)",
            re.I,
        )
        first_prompt=None
        for index in range(len(history)-1,-1,-1):
            row=history[index]
            if row.get("role")!="assistant":
                continue
            if prompt_pattern.search(row.get("content","")):
                first_prompt=index
                continue
            break
        if first_prompt is not None:
            root_index=next(
                (index for index in range(first_prompt-1,-1,-1)
                 if history[index].get("role")=="user" and history[index].get("content")),
                None,
            )
            if root_index is not None:
                root_question=history[root_index]["content"]
                root_topic=analyze_query(root_question).get("topic")
                latest_topic=analyze_query(question).get("topic")
                if latest_topic and root_topic and latest_topic!=root_topic:
                    return None
                contextual=root_question
                for row in history[root_index+1:]:
                    if row.get("role")=="user" and row.get("content"):
                        contextual+="\nScope clarification: "+row["content"]
                return contextual+"\nScope clarification: "+question
    if scope_only_reply and not invited_scope:
        def is_scope_fragment(value):
            has_scope=bool(
                resolve_department(value)
                or re.search(r"\b(?:b\.?\s*tech|m\.?\s*tech|mca|b\.?\s*voc|first year|fy|direct second year|lateral entry)\b",value,re.I)
                or re.search(r"\b20\d{2}\s*[-–/]\s*(?:\d{2}|20\d{2})\b",value)
                or _SYLLABUS_LEVEL.search(value)
            )
            return bool(
                has_scope
                and not analyze_query(value).get("topic")
                and not is_document_requirement_query(value)
            )

        root_index=next(
            (
                index for index in range(len(history)-1,-1,-1)
                if history[index].get("role")=="user"
                and history[index].get("content")
                and not is_scope_fragment(history[index]["content"])
            ),
            None,
        )
        if root_index is not None:
            contextual=history[root_index]["content"]
            for row in history[root_index+1:]:
                if row.get("role")=="user" and row.get("content") and is_scope_fragment(row["content"]):
                    contextual+="\nScope clarification: "+row["content"]
            return contextual+"\nScope clarification: "+question
    previous_user=next(
        (row.get("content","") for row in reversed(history)
         if row.get("role")=="user" and row.get("content")),
        "",
    )
    if previous_user:
        return previous_user+"\nScope clarification: "+question
    return None
