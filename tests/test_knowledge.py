import json
import asyncio
import re
import sqlite3
import unittest
import tempfile
import httpx
from collections import deque
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock, Mock, call, patch
from fastapi import BackgroundTasks, HTTPException

from pypdf import PdfWriter

from app.store import _chunks, _terms
from app.main import _admission_process_chunks, _compact_evidence, _compose_grounded_answer, _conversation_context, _coverage_metadatas, _filter_grounded_evidence, _format_attendance_answer, _format_category_wise_fee_answer, _format_clubs_answer, _format_faculty_answer, _format_named_faculty_profile_answer, _format_fee_answer, _format_hod_contact_answer, _format_placement_answer, _format_placement_recruiters_answer, _format_program_offerings_answer, _format_syllabus_answer, _indexed_metadatas, _is_academic_calendar_query, _is_exam_pattern_query, _is_exam_timetable_query, _is_source_location_query, _queue_source_refreshes, _refresh_official_academic_calendars, _refresh_official_exam_timetables, _schedule_answer, _source_location_answer, _syllabus_course_rows, _timetable_semester_code, _timetable_url_matches, _translate_grounded_answer, answer, generate, generate_extractively, scraper_stop, scraper_sync, source_references
from app.ingest import extract
from app.crawler import _crawlable_url, _public_host, _retryable_urls, _prioritize_unseen_seeds, _retry_unindexed_faculty_rosters, _seed_urls, _xml_payload_text, add_sitemap, extract_html, load_robots, needs_startup_crawl, request_stop
from app.agent import PCCOEKnowledgeAgent, _looks_multilingual, _model_query_plan, _needs_model_query_plan, _preserve_query_constraints
from app.config import settings
from app.taxonomy import classify_category, infer_department, extract_academic_year, resolve_department
from app.query_understanding import clarify_if_underspecified, detect_fee_subtopic, extract_named_person, is_person_profile_query, is_fee_category_breakdown_query, scope_clarification_followup, analyze_query, syllabus_course_terms, wants_comprehensive_answer
from app.conversations import ConversationStore


class KnowledgePipelineTests(unittest.TestCase):
    def setUp(self):
        self.provider_patches=[
            patch.object(settings,"llm_provider","mock"),
            patch.object(settings,"gemini_api_key",""),
            patch.object(settings,"groq_api_key",""),
            patch.object(settings,"source_storage_mode","persistent"),
            patch.object(settings,"crawl_mode","persistent"),
        ]
        for provider_patch in self.provider_patches:
            provider_patch.start()
        import app.crawler as crawler_module
        crawler_module._live_source_cache.clear()

    def tearDown(self):
        for provider_patch in reversed(self.provider_patches):
            provider_patch.stop()
        import app.crawler as crawler_module
        crawler_module._live_source_cache.clear()

    def test_on_demand_live_refresh_caches_page_without_persisting_it(self):
        import app.crawler as crawler_module

        class Response:
            status_code=200
            is_redirect=False
            headers={"content-type":"text/html"}
            content=b"<html><title>Admission process</title><body><main><h1>Admission process</h1><p>Applications open for BTech admission.</p></main></body></html>"
            text=""
            def raise_for_status(self): return None

        class Client:
            def __enter__(self): return self
            def __exit__(self,*args): return None
            def get(self,url):
                if url.endswith("/robots.txt"):
                    return Mock(status_code=404)
                return Response()

        url="https://www.pccoepune.com/admission-process"
        with patch.object(settings,"crawl_mode","on_demand_memory"), \
             patch("app.crawler.safe_url",return_value=True), \
             patch("app.crawler.httpx.Client",return_value=Client()), \
             patch("app.crawler.add_document") as persist:
            chunks=crawler_module.refresh_live_source(url)

        hits=crawler_module.cached_source_hits(url)
        self.assertGreater(chunks,0)
        self.assertTrue(any("Applications open" in hit["text"] for hit in hits))
        persist.assert_not_called()

    def test_on_demand_redirect_respects_destination_robots_rules(self):
        import app.crawler as crawler_module

        class Response:
            def __init__(self,status,headers=None,text="",content=b""):
                self.status_code=status
                self.headers=headers or {}
                self.text=text
                self.content=content
                self.is_redirect=status in {301,302,303,307,308}
            def raise_for_status(self): return None

        class Client:
            def __init__(self): self.urls=[]
            def __enter__(self): return self
            def __exit__(self,*args): return None
            def get(self,url):
                self.urls.append(url)
                if url=="https://www.pccoepune.com/robots.txt":
                    return Response(404)
                if url=="https://computer.pccoepune.com/robots.txt":
                    return Response(200,text="User-agent: *\nDisallow: /private/")
                if url=="https://www.pccoepune.com/start":
                    return Response(302,headers={"location":"https://computer.pccoepune.com/private/target"})
                raise AssertionError(f"Unexpected URL: {url}")

        client=Client()
        with patch.object(settings,"crawl_mode","on_demand_memory"), \
             patch("app.crawler.safe_url",return_value=True), \
             patch("app.crawler.httpx.Client",return_value=client):
            result=crawler_module.refresh_live_source("https://www.pccoepune.com/start")
        self.assertEqual(result,0)
        self.assertNotIn("https://computer.pccoepune.com/private/target",client.urls)

    def test_on_demand_mode_skips_disk_checkpoints_and_full_crawls(self):
        import app.crawler as crawler_module
        with patch.object(settings,"crawl_mode","on_demand_memory"), \
             patch("app.crawler._read_json") as read_json, \
             patch("app.crawler._write_json") as write_json:
            self.assertFalse(crawler_module.needs_startup_crawl())
            result=asyncio.run(crawler_module.crawl())
        self.assertEqual(result["status"],"on_demand")
        read_json.assert_not_called()
        write_json.assert_not_called()

    def test_on_demand_startup_and_manual_sync_do_not_schedule_a_crawl(self):
        import app.main as main_module
        background=BackgroundTasks()
        with patch.object(settings,"crawl_mode","on_demand_memory"), \
             patch("app.main.scheduler") as scheduler, \
             patch("app.main.crawler.recover_interrupted_worker") as recover, \
             patch("app.main.crawler.needs_startup_crawl") as needs_crawl:
            asyncio.run(main_module.start_scheduler())
            result=asyncio.run(scraper_sync(background))
        recover.assert_not_called()
        needs_crawl.assert_not_called()
        scheduler.add_job.assert_not_called()
        scheduler.start.assert_not_called()
        self.assertEqual(result["status"],"on_demand")
        self.assertEqual(background.tasks,[])

    def test_live_cache_expires_in_memory(self):
        import app.crawler as crawler_module
        url="https://www.pccoepune.com/admission-process"
        with patch("app.crawler.time.monotonic",return_value=100):
            crawler_module._cache_live_documents([("BTech admission process",{"url":url,"title":"Admission"})])
        with patch("app.crawler.time.monotonic",return_value=401):
            self.assertEqual(crawler_module.cached_source_hits(url),[])

    def test_live_cache_evicts_old_sources_at_its_chunk_limit(self):
        import app.crawler as crawler_module
        with patch("app.crawler._LIVE_CACHE_MAX_CHUNKS",1):
            crawler_module._cache_live_documents([("first PCCOE page",{"url":"https://www.pccoepune.com/first"})])
            crawler_module._cache_live_documents([("second PCCOE page",{"url":"https://www.pccoepune.com/second"})])
        self.assertEqual(len(crawler_module._live_source_cache),1)
        self.assertEqual(sum(len(rows) for _,rows in crawler_module._live_source_cache.values()),1)

    def test_agent_retrieves_relevant_temporary_live_chunks(self):
        import app.crawler as crawler_module
        url="https://www.pccoepune.com/admission-process"
        question="What is the BTech admission process?"
        crawler_module._cache_live_documents([(
            "Current BTech admission process: applications require eligibility documents.",
            {"url":url,"source_key":url,"source_id":url,"title":"BTech admission process","category":"Admissions","type":"HTML"},
        )])
        agent=PCCOEKnowledgeAgent()
        with patch("app.agent.search",return_value=[]), \
             patch.object(agent,"_expand_relevant_sources",side_effect=lambda question,hits:hits):
            hits=agent.retrieve(question,use_planner=False)
        self.assertTrue(any(hit.get("volatile") and "eligibility" in hit["text"] for hit in hits))

    def test_live_cache_expansion_prefers_fresh_chunks_over_persistent_copy(self):
        import app.crawler as crawler_module
        url="https://www.pccoepune.com/admission-process"
        metadata={"url":url,"source_key":url,"source_id":url,"title":"BTech admission process","category":"Admissions","type":"HTML"}
        crawler_module._cache_live_documents([("Current BTech admission process and eligibility documents.",metadata)])
        hits=crawler_module.search_live_cache("What is the BTech admission process?")
        agent=PCCOEKnowledgeAgent()
        with patch("app.agent.collection.get",return_value={
            "documents":["Stale BTech admission process information."],
            "metadatas":[metadata],
        }) as stored:
            expanded=agent._expand_relevant_sources("What is the BTech admission process?",hits)
        self.assertTrue(any("Current BTech" in hit["text"] for hit in expanded))
        self.assertFalse(any("Stale BTech" in hit["text"] for hit in expanded))
        stored.assert_not_called()

    def test_completed_index_refreshes_on_startup_only_after_configured_interval(self):
        from datetime import datetime,timedelta,timezone
        now=datetime(2026,11,3,12,tzinfo=timezone.utc)
        finished=(now-timedelta(hours=23)).isoformat()
        with patch("app.crawler.running",False), \
             patch("app.crawler.has_pending_checkpoint",return_value=False), \
             patch("app.crawler.status_snapshot",return_value={"status":"complete","finished_at":finished}), \
             patch.object(settings,"crawl_interval_hours",24):
            self.assertFalse(needs_startup_crawl(now))
        with patch("app.crawler.running",False), \
             patch("app.crawler.has_pending_checkpoint",return_value=False), \
             patch("app.crawler.status_snapshot",return_value={"status":"complete","finished_at":finished}), \
             patch.object(settings,"crawl_interval_hours",24):
            self.assertTrue(needs_startup_crawl(now+timedelta(hours=1)))

    def test_startup_always_resumes_pending_or_incomplete_crawls(self):
        from datetime import datetime,timezone
        now=datetime(2026,11,3,tzinfo=timezone.utc)
        with patch("app.crawler.running",False), \
             patch("app.crawler.has_pending_checkpoint",return_value=True), \
             patch("app.crawler.status_snapshot",return_value={"status":"complete","finished_at":now.isoformat()}):
            self.assertTrue(needs_startup_crawl(now))
        with patch("app.crawler.running",False), \
             patch("app.crawler.has_pending_checkpoint",return_value=False), \
             patch("app.crawler.status_snapshot",return_value={"status":"partial"}):
            self.assertTrue(needs_startup_crawl(now))

    def test_oversized_sitemap_is_revisited_after_queue_capacity_is_reached(self):
        sitemap="https://www.pccoepune.com/sitemap.xml"
        body=b"""<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
          <url><loc>https://www.pccoepune.com/a</loc></url>
          <url><loc>https://www.pccoepune.com/b</loc></url>
          <url><loc>https://www.pccoepune.com/c</loc></url>
        </urlset>"""
        queue=deque()
        visited=set()
        async def fetch(_url,_client,_limit,_timeout):
            return 200,body
        with patch("app.crawler.safe_url",return_value=True), \
             patch("app.crawler._read_scoped_redirects",new=AsyncMock(side_effect=fetch)), \
             patch.object(settings,"max_crawl_queue_urls",2):
            complete=asyncio.run(add_sitemap(sitemap,object(),queue,visited))
            self.assertFalse(complete)
            self.assertNotIn(sitemap,visited)
            self.assertEqual(list(queue),[
                "https://www.pccoepune.com/a",
                "https://www.pccoepune.com/b",
            ])
            queue.popleft()
            known=set(queue)
            known.add("https://www.pccoepune.com/a")
            complete=asyncio.run(add_sitemap(sitemap,object(),queue,visited,known_urls=known))
        self.assertTrue(complete)
        self.assertIn(sitemap,visited)
        self.assertEqual(list(queue),[
            "https://www.pccoepune.com/b",
            "https://www.pccoepune.com/c",
        ])

    def test_unprocessed_configured_seed_moves_ahead_of_saved_backlog(self):
        queue=_prioritize_unseen_seeds(
            ["old-page", "official-mechanical-roster", "later-page"],
            ["home", "official-mechanical-roster"],
            {"home"},
            ["stale-pdf-retry"],
        )
        self.assertEqual(list(queue),[
            "official-mechanical-roster",
            "stale-pdf-retry",
            "old-page",
            "later-page",
        ])

    def test_btech_program_clarification_keeps_the_admission_question_context(self):
        history=[
            {"role":"user","content":"What is the admission process of PCCOE?"},
            {"role":"assistant","content":"Which PCCOE admission route do you mean—B.Tech first year through CAP, direct second year/against CAP, MCA, or M.Tech?"},
        ]
        contextual=scope_clarification_followup("want specifically for b tech",history)
        self.assertEqual(contextual,"What is the admission process of PCCOE?\nScope clarification: want specifically for b tech")
        plan=analyze_query(contextual)
        self.assertEqual(plan["topic"],"admissions")
        self.assertEqual(plan["program"],"B.Tech")

    def test_syllabus_program_correction_keeps_original_question_context(self):
        history=[
            {"role":"user","content":"give me syllabus of machine learning from computer science and engineering(AI and ML)"},
            {"role":"assistant","content":"M.Tech Computer Engineering Machine Learning syllabus"},
        ]
        contextual=scope_clarification_followup("not m tech i want for b tech",history)
        self.assertEqual(contextual,"give me syllabus of machine learning from computer science and engineering(AI and ML)\nScope clarification: not m tech i want for b tech")
        plan=analyze_query(contextual)
        self.assertEqual(plan["topic"],"syllabus")
        self.assertEqual(plan["program"],"B.Tech")
        self.assertEqual(plan["department"],"Artificial Intelligence and Machine Learning")

    def test_syllabus_program_detection_does_not_mistake_mtech_for_btech(self):
        self.assertEqual(analyze_query("M.Tech Machine Learning syllabus for Computer Engineering")["program"],"M.Tech")
        corrected="M.Tech Computer Engineering syllabus; not M.Tech, I want B.Tech"
        self.assertEqual(analyze_query(corrected)["program"],"B.Tech")

    def test_program_offerings_intent_differs_from_curriculum_subject_questions(self):
        offering="What courses does PCCOE offer?"
        self.assertEqual(analyze_query(offering)["topic"],"programs")
        self.assertEqual(analyze_query(offering)["requested_information"],["complete_list"])
        self.assertTrue(wants_comprehensive_answer(offering))
        self.assertEqual(analyze_query("Which programs are available at the college?")["topic"],"programs")
        self.assertEqual(analyze_query("What courses are in the MCA syllabus?")["topic"],"syllabus")
        self.assertIsNone(analyze_query("Which student services does the college offer?")["topic"])
        self.assertTrue(wants_comprehensive_answer("Which student services does the college offer?"))

    def test_program_listing_expands_rows_across_chunks_and_ignores_curriculum_pdfs(self):
        question="What courses does PCCOE offer?"
        url="https://www.pccoepune.com/program-list.php"
        def listing(text,chunk):
            return {
                "text":text,
                "metadata":{
                    "title":"Official Courses and Programs","url":url,"source_key":url,
                    "source_id":url,"chunk":chunk,"category":"Programs and departments",
                    "department":"Institution-wide","type":"HTML",
                },
                "rank_score":0.8,"score":0.8,
            }
        hits=[
            listing(
                "UNDER-GRADUATE PROGRAMMES (B. Tech) | INTAKE | TOTAL\nSoftware Engineering | 60 | 120",
                0,
            ),
            listing(
                "POST-GRADUATE ENGINEERING PROGRAMMES (M. Tech) | INTAKE | TOTAL\n"
                "Applied Systems | 18 | 18\n"
                "OTHER POST-GRADUATE PROGRAMMES Master of Data Applications | 60 | 60\n"
                "B. Voc | INTAKE | TOTAL\nRenewable Energy | 30 | 60",
                1,
            ),
            {
                "text":"MCA semester curriculum lists Programming Languages and Database Systems.",
                "metadata":{
                    "title":"MCA Curriculum","url":"https://www.pccoepune.com/mca-syllabus.pdf",
                    "category":"Syllabus and curriculum","type":"PDF",
                },
                "rank_score":0.99,"score":0.99,
            },
        ]
        result=_format_program_offerings_answer(question,hits)
        self.assertIsNotNone(result)
        message,used=result
        self.assertIn("Software Engineering",message)
        self.assertIn("Applied Systems",message)
        self.assertIn("Renewable Energy",message)
        self.assertIn("**Undergraduate (B.Tech)** [1]",message)
        self.assertIn("**Postgraduate engineering (M.Tech)** [1]",message)
        self.assertIn("**Other postgraduate programs** [1]",message)
        self.assertIn("Master of Data Applications",message)
        self.assertNotIn("Programming Languages",message)
        self.assertEqual({hit["metadata"]["url"] for hit in used},{url})
        refs=source_references(used)
        self.assertEqual([item["url"] for item in refs],[url])

    def test_program_offerings_filter_rejects_curriculum_and_unrelated_pages(self):
        question="What courses does PCCOE offer?"
        listing={
            "text":"UNDER-GRADUATE PROGRAMMES | INTAKE | TOTAL\nSoftware Engineering | 60 | 120",
            "metadata":{
                "title":"Courses for Study","url":"https://www.pccoepune.com/courses-for-study.php",
                "category":"Programs and departments","type":"HTML","department":"Institution-wide",
            },
        }
        curriculum={
            "text":"MCA Course Structure: Database Systems and Programming Languages.",
            "metadata":{
                "title":"MCA Course Structure","url":"https://www.pccoepune.com/mca-regulations.pdf",
                "category":"Syllabus and curriculum","type":"PDF","department":"Institution-wide",
            },
        }
        self.assertEqual(_filter_grounded_evidence(question,[curriculum,listing]),[listing])
        self.assertIsNone(_format_program_offerings_answer(question,[curriculum]))

    def test_program_query_expands_the_entire_official_listing_source(self):
        question="What courses does PCCOE offer?"
        url="https://www.pccoepune.com/program-list.php"
        base={
            "text":"UNDER-GRADUATE PROGRAMMES | INTAKE | TOTAL\nSoftware Engineering | 60 | 120",
            "metadata":{
                "title":"Official Courses for Study","url":url,"source_key":url,
                "source_id":url,"chunk":0,"category":"Programs and departments",
                "department":"Institution-wide","type":"HTML",
            },
            "rank_score":0.8,"score":0.8,"line_coverage":0.1,
        }
        unrelated={
            "text":"MCA Course Structure: Database Systems and Programming Languages.",
            "metadata":{
                "title":"MCA Course Structure","url":"https://www.pccoepune.com/mca-regulations.pdf",
                "source_key":"https://www.pccoepune.com/mca-regulations.pdf",
                "category":"Programs and departments","type":"PDF",
                "department":"Institution-wide",
            },
            "rank_score":0.99,"score":0.99,
        }
        expanded_chunk={
            "text":"POST-GRADUATE PROGRAMMES | INTAKE | TOTAL\nApplied Systems | 18 | 18",
            "metadata":{**base["metadata"],"chunk":1},
        }
        with patch("app.agent.collection.get",return_value={
            "documents":[base["text"],expanded_chunk["text"]],
            "metadatas":[base["metadata"],expanded_chunk["metadata"]],
        }):
            expanded=PCCOEKnowledgeAgent()._expand_relevant_sources(question,[unrelated,base])
        self.assertIn(expanded_chunk["text"],[hit["text"] for hit in expanded])
        self.assertFalse(any("Course Structure" in hit["metadata"].get("title","") for hit in expanded))

    def test_program_offerings_answer_cites_only_the_indexed_official_listing(self):
        question="What courses does PCCOE offer?"
        url="https://www.pccoepune.com/courses-for-study.php"
        hit={
            "text":"UNDER-GRADUATE PROGRAMMES | INTAKE | TOTAL\nSoftware Engineering | 60 | 120",
            "metadata":{
                "title":"Courses for Study","url":url,"source_key":url,"source_id":url,"chunk":0,
                "category":"Programs and departments","type":"HTML","department":"Institution-wide",
            },
            "rank_score":0.8,"score":0.8,
        }
        unrelated={
            "text":"MCA regulation semester contains Programming Languages.",
            "metadata":{
                "title":"MCA Regulations","url":"https://www.pccoepune.com/mca-regulations.pdf",
                "category":"Syllabus and curriculum","type":"PDF","department":"Institution-wide",
            },
            "rank_score":0.99,"score":0.99,
        }
        with patch("app.main._model_query_plan",return_value=((),None,False)), \
             patch("app.main.knowledge_agent.retrieve",return_value=[unrelated,hit]), \
             patch("app.main.collection.get",return_value={"documents":[],"metadatas":[]}), \
             patch("app.main._refresh_retrieved_sources"):
            result=answer(question)
        self.assertIn("Software Engineering",result["answer"])
        self.assertEqual([source["url"] for source in result["sources"]],[url])
        self.assertIn("[1]",result["answer"])
        self.assertNotIn("MCA Regulations",result["answer"])

    def test_followup_answer_uses_prior_admission_question_and_formats_steps(self):
        history=[
            {"role":"user","content":"What is the admission process of PCCOE?"},
            {"role":"assistant","content":"Which PCCOE admission route do you mean—B.Tech first year through CAP, direct second year/against CAP, MCA, or M.Tech?"},
        ]
        hit={
            "text":"First Year B.Tech CAP Admission\nStep 1: Complete seat acceptance through the CET login.\nStep 2: Fill out the ERP Admission Form and print it before reporting to PCCOE.",
            "metadata":{"title":"B.Tech Admissions PCCOE","url":"https://www.pccoepune.com/admission-home.php","source_key":"https://www.pccoepune.com/admission-home.php","category":"Admissions","type":"HTML"},
            "score":0.9,"rank_score":0.9,"coverage":0.9,"line_coverage":0.9,
        }
        with patch.object(settings,"llm_provider","mock"), patch("app.main.knowledge_agent.retrieve",return_value=[hit]) as retrieve, patch("app.main._refresh_retrieved_sources"), patch("app.main._live_web_answer",return_value=None):
            result=answer("want specifically for b tech",history)
        self.assertIn("Step 1: Complete seat acceptance",result["answer"])
        self.assertIn("Step 2: Fill out the ERP Admission Form",result["answer"])
        self.assertIn("admission process",retrieve.call_args.args[0].lower())

    def test_broad_admission_question_asks_for_program_route(self):
        clarification=clarify_if_underspecified("What is the admission process of PCCOE?")
        self.assertIn("Which PCCOE admission route",clarification)

    def test_standalone_greeting_skips_model_planning_and_retrieval(self):
        with patch("app.main._model_query_plan") as planner, \
             patch("app.main.knowledge_agent.retrieve") as retrieve:
            result=answer("hii")
        self.assertEqual(result["generation"],"greeting")
        self.assertIn("PCCOE admissions",result["answer"])
        planner.assert_not_called()
        retrieve.assert_not_called()

    def test_broad_syllabus_question_requests_missing_scope_before_search(self):
        clarification=clarify_if_underspecified("What is the syllabus of PCCOE?")
        self.assertIn("department",clarification)
        self.assertIn("program",clarification)
        self.assertIn("year/semester",clarification)
        self.assertIn("year/semester",clarify_if_underspecified("Civil B.Tech syllabus"))
        self.assertIn("program",clarify_if_underspecified("Civil third year syllabus"))
        self.assertIn("department",clarify_if_underspecified("B.Tech third year syllabus"))
        self.assertIsNone(clarify_if_underspecified("Civil B.Tech third year syllabus"))

    def test_failed_subject_question_is_academic_policy_not_syllabus(self):
        question="what if i fail in one subject at semester exams"
        self.assertEqual(analyze_query(question)["topic"],"academic_policy")
        self.assertIsNone(clarify_if_underspecified(question))

    def test_english_answer_skips_model_planner_for_latency(self):
        with patch.object(settings,"llm_provider","mock"), \
             patch("app.main._model_query_plan") as planner, \
             patch("app.main.knowledge_agent.retrieve",return_value=[]) as retrieve, \
             patch("app.main._live_web_answer",return_value=None):
            answer("Civil B.Tech third year syllabus for academic regulation 2023 full curriculum structure")
        planner.assert_not_called()
        retrieve.assert_called_once()
        self.assertFalse(retrieve.call_args.kwargs["use_planner"])

    def test_configured_model_plans_short_ambiguous_and_multipart_questions(self):
        for question in (
            "Who is Mira Sen?",
            "Civil department head",
            "AI ML syllabus",
            "PCCOE B.Tech annual fee for 2026",
        ):
            with self.subTest(question=question):
                self.assertTrue(_needs_model_query_plan(question))
        self.assertFalse(_needs_model_query_plan(
            "Civil B.Tech third year syllabus for academic regulation 2023 full curriculum structure"
        ))
        self.assertTrue(_needs_model_query_plan(
            "What about it?",
            [{"role":"user","content":"What are PCCOE's admission rules?"}],
        ))
        self.assertTrue(_needs_model_query_plan("kitni fees for B.Tech?"))
        self.assertTrue(_needs_model_query_plan(
            "Compare the fees and admission rules for both programs, including all categories and deadlines and the required documents",
        ))

    def test_detailed_question_defers_planner_until_retrieval_needs_it(self):
        question="Civil B.Tech third year syllabus for academic regulation 2023 full curriculum structure"
        hit={
            "text":"Civil Engineering B.Tech third year syllabus curriculum structure for academic regulation 2023.",
            "metadata":{
                "title":"Civil Engineering B.Tech Syllabus","url":"https://civil.pccoepune.com/syllabus",
                "category":"Syllabus and curriculum","department":"Civil Engineering",
            },
            "rank_score":0.9,"score":0.9,"coverage":0.9,"line_coverage":0.9,
        }
        with patch.object(settings,"llm_provider","groq"), \
             patch.object(settings,"groq_api_key","unit-test-key"), \
             patch("app.agent.search",return_value=[hit]), \
             patch("app.agent._model_query_variants") as planner, \
             patch("app.agent.PCCOEKnowledgeAgent._expand_relevant_sources",return_value=[hit]):
            result=PCCOEKnowledgeAgent().retrieve(question,use_planner=True)
        self.assertEqual(result,[hit])
        planner.assert_not_called()

    def test_weak_initial_retrieval_still_invokes_runtime_planner_lazily(self):
        question="Civil B.Tech third year syllabus for academic regulation 2023 full curriculum structure"
        weak_hit={
            "text":"A broad academic document without the requested syllabus detail.",
            "metadata":{"title":"Academic documents","url":"https://www.pccoepune.com/academics","category":"Academic policies and regulations"},
            "rank_score":0.1,"score":0.1,"line_coverage":0.0,
        }
        with patch.object(settings,"llm_provider","groq"), \
             patch.object(settings,"groq_api_key","unit-test-key"), \
             patch("app.agent.search",return_value=[weak_hit]) as search_calls, \
             patch("app.agent._model_query_variants",return_value=("Civil B.Tech third year syllabus curriculum structure",)) as planner, \
             patch("app.agent.PCCOEKnowledgeAgent._expand_relevant_sources",side_effect=lambda _question,hits:hits):
            result=PCCOEKnowledgeAgent().retrieve(question,use_planner=True)
        planner.assert_called_once()
        self.assertGreaterEqual(search_calls.call_count,2)
        self.assertTrue(result)

    def test_startup_keeps_persistent_crawl_resume_enabled(self):
        from app.main import start_scheduler
        with patch("app.main.crawler.recover_interrupted_worker") as recover, \
             patch("app.main.crawler.needs_startup_crawl",return_value=True) as needs_crawl, \
        patch("app.main.crawler.crawl",new=Mock(return_value="crawl task")) as crawl, \
             patch("app.main.asyncio.create_task") as create_task, \
             patch.object(settings,"crawl_interval_hours",0):
            asyncio.run(start_scheduler())
        recover.assert_called_once_with()
        needs_crawl.assert_called_once_with()
        create_task.assert_called_once_with("crawl task")

    def test_short_name_without_configured_provider_keeps_existing_retrieval_fallback(self):
        question="Who is Mira Sen?"
        with patch("app.main._model_query_plan") as planner, \
             patch("app.main.knowledge_agent.retrieve",return_value=[]) as retrieve, \
             patch("app.main._live_web_answer",return_value=None):
            answer(question)
        planner.assert_not_called()
        retrieve.assert_called_once()
        self.assertEqual(retrieve.call_args.args[0],question)
        self.assertFalse(retrieve.call_args.kwargs["use_planner"])

    def test_exam_pattern_timetable_matches_requested_pccoe_pdf_scope(self):
        question="FY B.Tech exam pattern Sem-II 2023-24"
        self.assertTrue(_is_exam_pattern_query(question))
        self.assertTrue(_timetable_url_matches(
            question,
            "https://www.pccoepune.com/pdf/timetable/2023-24/Time%20Table%20ETE%20FY%20B.Tech%20Sem-II%20Pattern%202023-24.pdf",
        ))
        self.assertFalse(_timetable_url_matches(
            question,
            "https://www.pccoepune.com/pdf/timetable/2023-24/Time%20Table%20Summer%20Term%20ETE%20FY%20B.Tech%20Pattern%202023-24.pdf",
        ))
        self.assertFalse(_timetable_url_matches(
            question,
            "https://www.pccoepune.com/pdf/timetable/2023-24/Time%20Table%20ETE%20FY%20B.Tech%20Sem-I%20Pattern%202023-24.pdf",
        ))
        self.assertFalse(_timetable_url_matches(
            question,
            "https://www.pccoepune.com/pdf/timetable/2023-24/Time%20Table%20ETE%20FY%20B.Tech%20Sem-II%20Pattern%202020-21.pdf",
        ))

    def test_calendar_request_does_not_route_to_exam_timetable_lookup(self):
        question="Give me the academic calendar for 2037–2038"
        self.assertTrue(_is_academic_calendar_query(question))
        self.assertFalse(_is_exam_timetable_query(question))

    def test_generic_timetable_location_uses_indexed_landing_page_and_asks_for_scope(self):
        question="Where is the timetable for my semester?"
        index_url="https://www.pccoepune.com/timetable-examinations.php"
        landing={
            "text":"PCCoE Examination Timetables. Official UG and PG exam timetable listings with links to published schedules.",
            "metadata":{
                "title":"PCCoE Examination Timetables | UG & PG Exam Schedules",
                "url":index_url,"source_key":index_url,"source_id":"timetable-index",
                "category":"Academic calendars and schedules","type":"HTML",
            },
            "rank_score":0.8,"score":0.8,
        }
        unrelated=[
            {
                "text":"B.Voc examination timetable Semester V 2021-22.",
                "metadata":{"title":"B.Voc Sem-V Examination Timetable 2021-22.pdf","url":"https://www.pccoepune.com/bvoc-2021.pdf","category":"Academic calendars and schedules","type":"PDF"},
                "rank_score":0.99,"score":0.99,
            },
            {
                "text":"M.Tech examination timetable Semester II 2021-22.",
                "metadata":{"title":"M.Tech Sem-II Examination Timetable 2021-22.pdf","url":"https://www.pccoepune.com/mtech-2021.pdf","category":"Academic calendars and schedules","type":"PDF"},
                "rank_score":0.98,"score":0.98,
            },
            {
                "text":"MCA examination timetable Semester IV 2021-22.",
                "metadata":{"title":"MCA Sem-IV Examination Timetable 2021-22.pdf","url":"https://www.pccoepune.com/mca-2021.pdf","category":"Academic calendars and schedules","type":"PDF"},
                "rank_score":0.97,"score":0.97,
            },
        ]
        self.assertTrue(_is_source_location_query(question))
        with patch("app.main.collection.get",return_value={
            "documents":[landing["text"]],"metadatas":[landing["metadata"]],
        }):
            result=_source_location_answer(question,unrelated)
        self.assertIn("You can find the official",result["answer"])
        self.assertIn("Which program/department and semester",result["answer"])
        self.assertEqual(len(result["sources"]),1)
        self.assertEqual(result["sources"][0]["url"],index_url)
        self.assertNotIn(".pdf",result["answer"].lower())
        self.assertNotIn("2021-22",result["answer"])
        self.assertEqual(result["generation"],"source-location")

    def test_timetable_location_answer_does_not_attach_unrelated_pdfs_when_landing_page_missing(self):
        question="Where can I find the exam timetable?"
        unrelated={
            "text":"MCA exam timetable for Semester II in 2021-22.",
            "metadata":{
                "title":"MCA Sem-II timetable.pdf","url":"https://www.pccoepune.com/mca-old.pdf",
                "category":"Academic calendars and schedules","type":"PDF",
            },
            "rank_score":0.9,"score":0.9,
        }
        with patch("app.main.collection.get",return_value={"documents":[],"metadatas":[]}):
            result=_source_location_answer(question,[unrelated])
        self.assertEqual(result["sources"],[])
        self.assertIn("couldn’t locate a relevant official PCCOE page",result["answer"])

    def test_specific_historical_timetable_location_is_labeled_and_title_is_readable(self):
        question="Where is the B.Tech Semester VII timetable for academic year 2021-22?"
        landing_url="https://www.pccoepune.com/timetable-examinations.php"
        landing={
            "text":"PCCoE Examination Timetables: official published exam schedules.",
            "metadata":{"title":"PCCoE Examination Timetables","url":landing_url,"category":"Academic calendars and schedules","type":"HTML"},
            "rank_score":0.8,"score":0.8,
        }
        old_pdf={
            "text":"B.Tech Summative Assessment timetable for Academic Year 2021-22 Semester VII.",
            "metadata":{
                "title":"B.Tech_Sem-VII_Examination_Timetable_2021-22.pdf",
                "url":"https://www.pccoepune.com/pdf/B.Tech_Sem-VII_Examination_Timetable_2021-22.pdf",
                "category":"Academic calendars and schedules","type":"PDF",
                "academic_year":"2021-22",
            },
            "rank_score":0.9,"score":0.9,
        }
        with patch("app.main.collection.get",return_value={"documents":[],"metadatas":[]}):
            result=_source_location_answer(question,[old_pdf,landing])
        self.assertIn("historical (2021-22)",result["answer"])
        self.assertIn("not verified as current",result["answer"])
        self.assertTrue(any("B.Tech Sem-VII Examination Timetable 2021-22"==item["title"] for item in result["sources"]))
        self.assertTrue(all(".pdf" not in item["title"].lower() for item in result["sources"]))

    def test_timetable_location_route_skips_bulk_pdf_discovery_and_returns_landing_page(self):
        question="Where is the timetable for my semester?"
        index_url="https://www.pccoepune.com/timetable-examinations.php"
        page={
            "text":"PCCoE Examination Timetables: official UG and PG examination schedules.",
            "metadata":{
                "title":"PCCoE Examination Timetables","url":index_url,
                "category":"Academic calendars and schedules","type":"HTML",
            },
        }
        with patch.object(settings,"llm_provider","mock"), \
             patch("app.main._model_query_plan",return_value=((),None,False)), \
             patch("app.main.knowledge_agent.retrieve",return_value=[]), \
             patch("app.main.collection.get",return_value={
                 "documents":[page["text"]],"metadatas":[page["metadata"]],
             }), \
             patch("app.main._refresh_official_exam_timetables") as discover:
            result=answer(question)
        discover.assert_not_called()
        self.assertEqual(result["generation"],"source-location")
        self.assertEqual([source["url"] for source in result["sources"]],[index_url])

    def test_source_refresh_is_queued_off_request_path_with_deduplication(self):
        first="https://www.pccoepune.com/calendar.php"
        second="https://www.pccoepune.com/timetable.pdf"
        thread=Mock()
        with patch("app.main._source_refresh_times",{}), \
             patch("app.main.crawler.safe_url",return_value=True), \
             patch("app.main.threading.Thread",return_value=thread) as thread_factory, \
             patch("app.main.crawler.refresh_live_source") as refresh:
            count=_queue_source_refreshes(
                [first,first,second],"schedule question",limit=2,timeout=8
            )
            self.assertEqual(count,2)
            thread_factory.assert_called_once()
            thread.start.assert_called_once()
            refresh.assert_not_called()
            thread_factory.call_args.kwargs["target"]()
        self.assertEqual(refresh.call_count,2)
        self.assertTrue(all(call.kwargs["timeout"]==8 for call in refresh.call_args_list))

    def test_rewrites_preserve_single_year_semester_and_exam_type(self):
        question="When is the B.Tech 7th-semester summative assessment in 2037?"
        rewritten=_preserve_query_constraints(question,"B.Tech examination dates")
        self.assertIn("2037",rewritten)
        self.assertRegex(rewritten,r"7th\s*-\s*semester|7th-semester")
        self.assertIn("summative assessment",rewritten.lower())
        self.assertEqual(analyze_query(question)["semester"],"7")
        self.assertEqual(_timetable_semester_code(question),"VII")
        self.assertEqual(_timetable_semester_code("B.Tech Sem-V exam date"),"V")

    def test_schedule_evidence_must_match_program_year_and_seventh_semester(self):
        question="B.Tech 7th-semester exam start date in 2037"
        def make_hit(title,text,url):
            return {
                "text":text,
                "metadata":{"title":title,"url":url,"category":"Examinations and assessment","type":"PDF"},
                "score":0.9,"rank_score":0.9,
            }
        matching=make_hit(
            "B.Tech Sem-VII Examination Timetable 2037-38",
            "B.Tech Summative Assessment Timetable 2037-38 Semester VII exam dates.",
            "https://www.pccoepune.com/timetable-B.Tech-Sem-VII-2037-38.pdf",
        )
        wrong_semester=make_hit(
            "B.Tech Sem-V Examination Timetable 2037-38",
            "B.Tech Summative Assessment Timetable 2037-38 Semester V exam dates.",
            "https://www.pccoepune.com/timetable-B.Tech-Sem-V-2037-38.pdf",
        )
        wrong_program=make_hit(
            "M.Tech Sem-VII Examination Timetable 2037-38",
            "M.Tech Summative Assessment Timetable 2037-38 Semester VII exam dates.",
            "https://www.pccoepune.com/timetable-M.Tech-Sem-VII-2037-38.pdf",
        )
        self.assertEqual(
            _filter_grounded_evidence(question,[wrong_program,wrong_semester,matching]),
            [matching],
        )

    def test_exam_start_date_uses_first_exam_row_not_revision_date_or_page_dump(self):
        url="https://www.pccoepune.com/pdf/timetable/2037-38/Exam Time Table-B.Tech-Sem-VII.pdf"
        hit={
            "text":"Page 1 | Summative Assessment Time Table | Ref.No: PCCOE/Exam/01 | Date:14/10/2037 | AcademicYear:2037-38 | Semester: VII | Date & Day | Course ABC101 | 18/11/2037 Wednesday | Course ABC102 | 20/11/2037 Friday",
            "metadata":{"title":"B.Tech Sem-VII Examination Time Table","url":url,"page":1,"type":"PDF","category":"Academic calendars and schedules"},
            "score":0.9,"rank_score":0.9,
        }
        result=_schedule_answer("B.Tech 7th-semester exam start date for 2037–2038",[hit])
        self.assertIsNotNone(result)
        message,used=result
        self.assertIn("18 November 2037",message)
        self.assertNotIn("14 October 2037",message)
        self.assertNotIn("20 November 2037",message)
        self.assertIn("[1]",message)
        self.assertEqual(used,[hit])
        self.assertEqual(
            source_references(used)[0]["url"],
            "https://www.pccoepune.com/pdf/timetable/2037-38/Exam%20Time%20Table-B.Tech-Sem-VII.pdf#page=1",
        )

    def test_exam_answer_does_not_infer_dates_from_document_metadata(self):
        hit={
            "text":"Summative Assessment Time Table | Ref.No: PCCOE/Exam/01 | Date:14/10/2037 | AcademicYear:2037-38 | Semester: VII",
            "metadata":{"title":"B.Tech Sem-VII Examination Time Table","url":"https://www.pccoepune.com/timetable.pdf","category":"Academic calendars and schedules"},
            "score":0.9,"rank_score":0.9,
        }
        result=_schedule_answer("B.Tech 7th-semester exam start date for 2037–2038",[hit])
        self.assertIsNotNone(result)
        self.assertIn("does not expose a verifiable exam date",result[0])
        self.assertNotIn("14 October 2037",result[0])
        self.assertIn("[1]",result[0])

    def test_conflicting_timetables_are_cited_without_claiming_which_is_latest(self):
        hits=[
            {
                "text":"Summative Assessment Time Table | AcademicYear:2037-38 | Semester: VII | Course ABC101 | 18/11/2037 Wednesday",
                "metadata":{"title":"B.Tech Sem-VII Timetable revision A","url":"https://www.pccoepune.com/timetable-a.pdf","category":"Academic calendars and schedules"},
                "rank_score":0.95,
            },
            {
                "text":"Summative Assessment Time Table | AcademicYear:2037-38 | Semester: VII | Course ABC101 | 20/11/2037 Friday",
                "metadata":{"title":"B.Tech Sem-VII Timetable revision B","url":"https://www.pccoepune.com/timetable-b.pdf","category":"Academic calendars and schedules"},
                "rank_score":0.9,
            },
        ]
        result=_schedule_answer("B.Tech 7th-semester exam start date for 2037–2038",hits)
        self.assertIsNotNone(result)
        message,used=result
        self.assertIn("different first exam dates",message)
        self.assertIn("18 November 2037",message)
        self.assertIn("20 November 2037",message)
        self.assertIn("does not establish which schedule is latest",message)
        self.assertNotIn("currently scheduled",message.lower())
        self.assertEqual(len(source_references(used)),2)

    def test_calendar_discovery_queues_only_matching_configured_pdf(self):
        index="https://www.pccoepune.com/academic-calendar.php"
        matching="https://www.pccoepune.com/pdf/calendar/Academic-Calendar-B.Tech-2037-38.pdf"
        page=(
            f"Link: B.Tech Academic Calendar 2037-38 | {matching}\n"
            "Link: M.Tech Academic Calendar 2037-38 | https://www.pccoepune.com/pdf/calendar/Academic-Calendar-M.Tech-2037-38.pdf\n"
            "Link: B.Tech Academic Calendar 2036-37 | https://www.pccoepune.com/pdf/calendar/Academic-Calendar-B.Tech-2036-37.pdf\n"
        )
        with patch.object(settings,"seed_urls",index), \
             patch("app.main.collection") as collection, \
             patch("app.main._queue_source_refreshes") as queue_refresh, \
             patch("app.main.crawler.safe_url",return_value=True):
            collection.get.return_value={"documents":[page]}
            urls=_refresh_official_academic_calendars("B.Tech academic calendar 2037–2038")
        self.assertEqual(urls,[matching])
        queue_refresh.assert_called_once_with(
            [index,matching],"B.Tech academic calendar 2037–2038",limit=5,timeout=8
        )

    def test_calendar_question_uses_calendar_discovery_and_abstains_without_evidence(self):
        question="Give me the academic calendar for 2037–2038"
        with patch.object(settings,"llm_provider","mock"), \
             patch("app.main._refresh_official_academic_calendars",return_value=[]) as calendar_refresh, \
             patch("app.main._refresh_official_exam_timetables") as exam_refresh, \
             patch("app.main.knowledge_agent.retrieve",return_value=[]), \
             patch("app.main._live_web_answer",return_value=None):
            result=answer(question)
        calendar_refresh.assert_called_once_with(question)
        exam_refresh.assert_not_called()
        self.assertIn("couldn’t find an indexed official PCCOE passage",result["answer"])
        self.assertEqual(result["sources"],[])

    def test_large_scanned_pdf_uses_local_ocr_fallback_despite_file_size(self):
        page=Mock()
        page.extract_text.return_value=""
        reader=Mock()
        reader.pages=[page]
        with patch("app.ingest.PdfReader",return_value=reader), \
             patch("app.ingest._page_has_images",return_value=True), \
             patch("app.ingest._rapid_ocr_pages",return_value="Official syllabus page with readable course text and extracted academic course details. "*2):
            docs=extract("large-syllabus.pdf",b"x"*20_000_001,"https://computer.pccoepune.com/large-syllabus.pdf")
        self.assertEqual(len(docs),1)
        self.assertEqual(docs[0][1]["extraction"],"rapidocr-ocr")
        self.assertGreater(len(docs[0][0]),80)

    def test_timetable_refresh_queues_only_matching_official_pdf(self):
        question="FY B.Tech exam pattern Sem-II 2023-24"
        page="Link: View | https://www.pccoepune.com/pdf/timetable/2023-24/Time Table ETE FY B.Tech Sem-II Pattern 2023-24.pdf\n"
        collection=Mock()
        collection.get.return_value={"documents":[page]}
        selected="https://www.pccoepune.com/pdf/timetable/2023-24/Time Table ETE FY B.Tech Sem-II Pattern 2023-24.pdf"
        with patch("app.main._queue_source_refreshes") as queue_refresh, \
             patch("app.main.crawler.safe_url",return_value=True), \
             patch("app.main.collection",collection):
            self.assertEqual(_refresh_official_exam_timetables(question),[selected])
        queue_refresh.assert_called_once_with(
            ["https://www.pccoepune.com/timetable-examinations.php",selected],
            question,limit=5,timeout=8,
        )

    def test_exam_pattern_answer_uses_refreshed_pdf_evidence_and_citations(self):
        question="FY B.Tech exam pattern Sem-I 2023-24"
        url="https://www.pccoepune.com/pdf/timetable/2023-24/Time%20Table%20ETE%20FY%20B.Tech%20Sem-I%20Pattern%202023-24.pdf"
        hit={
            "text":"FY B.Tech Semester-I Pattern 2023-24. Subject ABC101: Mathematics. Exam date: 12 June 2024. Time: 10:00 AM.",
            "metadata":{"title":"Official PCCOE timetable PDF","url":url,"page":1,"category":"Examinations","chunk":0,"source_id":url},
            "score":0.9,"rank_score":0.9,"coverage":0.8,"line_coverage":0.8,
        }
        sources=[{"id":"[1]","title":"Official PCCOE timetable PDF","url":url}]
        with patch.object(settings,"llm_provider","mock"), \
             patch("app.main._model_query_plan",return_value=((),None,False)), \
             patch("app.main._refresh_official_exam_timetables",return_value=[url]), \
             patch("app.main.knowledge_agent.retrieve",return_value=[]), \
             patch("app.main.search",return_value=[]), \
             patch("app.main._exam_timetable_evidence",return_value=[hit]), \
             patch("app.main._refresh_retrieved_sources"), \
             patch("app.main._compose_grounded_answer",return_value=("Subject ABC101: Mathematics, 12 June 2024 at 10:00 AM. [1]",sources,"model")) as compose:
            result=answer(question)
        self.assertIn("ABC101",result["answer"])
        self.assertEqual(result["sources"],sources)
        self.assertEqual(result["generation"],"model")
        self.assertIn(hit,compose.call_args.args[1])

    def test_exam_pattern_with_unreadable_pdf_reports_extraction_failure(self):
        question="FY B.Tech exam pattern Sem-II 2023-24"
        url="https://www.pccoepune.com/pdf/timetable/2023-24/Time Table ETE FY B.Tech Sem-II Pattern 2023-24.pdf"
        hit={
            "text":"PCCOE examination timetable links for FY B.Tech.",
            "metadata":{"title":"PCCOE examination timetable","url":"https://www.pccoepune.com/timetable-examinations.php","category":"Examinations"},
            "score":0.8,"rank_score":0.8,"coverage":0.8,"line_coverage":0.8,
        }
        with patch.object(settings,"llm_provider","mock"), \
             patch("app.main._model_query_plan",return_value=((),None,False)), \
             patch("app.main._refresh_official_exam_timetables",return_value=[url]), \
             patch("app.main.knowledge_agent.retrieve",return_value=[hit]), \
             patch("app.main.search",return_value=[]), \
             patch("app.main._refresh_retrieved_sources"), \
             patch("app.main._exam_timetable_evidence",return_value=[ ]):
            result=answer(question)
        self.assertEqual(result["generation"],"exam-pattern-pdf-unreadable")
        self.assertIn("couldn’t extract its contents",result["answer"])
        self.assertNotIn("go to the website",result["answer"].lower())

    def test_persistent_crawler_controls_require_an_admin_token(self):
        background=BackgroundTasks()
        with patch.object(settings,"admin_token","test-admin-token"), \
             patch("app.main.crawler.running",False):
            with self.assertRaises(HTTPException):
                asyncio.run(scraper_sync(background))
            result=asyncio.run(scraper_sync(background,x_admin_token="test-admin-token"))
        self.assertEqual(result,{"status":"started"})
        self.assertEqual(len(background.tasks),1)
        with patch.object(settings,"admin_token","test-admin-token"), \
             patch("app.main.crawler.request_stop",return_value={"status":"stopping","running":True}) as stop:
            result=scraper_stop(x_admin_token="test-admin-token")
        stop.assert_called_once_with()
        self.assertEqual(result["status"],"stopping")

    def test_model_search_queries_do_not_override_user_intent(self):
        question="What is the PCCOE attendance requirement, and what happens if I fall short?"
        with patch.object(settings,"llm_provider","mock"), \
             patch("app.main._has_configured_model",return_value=True), \
             patch("app.main._model_query_plan",return_value=(("PCCOE exam timetable 2026-27",),None,True)), \
             patch("app.main.knowledge_agent.retrieve",return_value=[]) as retrieve, \
             patch("app.main._refresh_retrieved_sources"), \
             patch("app.main._schedule_answer") as schedule:
            answer(question)
        retrieve.assert_called_once()
        self.assertEqual(retrieve.call_args.args[0],question)
        schedule.assert_not_called()

    def test_extractive_fallback_keeps_relevant_chunks_from_same_policy_page(self):
        question="What is the PCCOE attendance requirement, and what happens if I fall short?"
        url="https://www.pccoepune.com/pdf/RR/B.Tech-R&R-V2.4.pdf"
        hits=[
            {"text":"6.3 Attendance Requirement: The Institute expects all B.Tech students to attend 100% lectures. A shortfall of up to 25% may be condoned for valid reasons with appropriate evidence. A minimum attendance of 75% in each course is required.","metadata":{"title":"B.Tech-R&R-V2.4.pdf","url":url,"page":12,"category":"Admissions","chunk":0},"rank_score":0.6,"score":0.6,"coverage":0.4,"line_coverage":0.3},
            {"text":"iii. A student who has not attended the minimum 75% of conducted classes shall be declared Detained and shall not be permitted to attend the SA.","metadata":{"title":"B.Tech-R&R-V2.4.pdf","url":url,"page":12,"category":"Admissions","chunk":1},"rank_score":0.2,"score":0.2,"coverage":0.01,"line_coverage":0.01},
        ]
        with patch.object(settings,"llm_provider","mock"), \
             patch("app.main._model_query_plan",return_value=((),None,False)), \
             patch("app.main.knowledge_agent.retrieve",return_value=hits), \
             patch("app.main._refresh_retrieved_sources"):
            result=answer(question)
        self.assertIn("75%",result["answer"])
        self.assertIn("detained",result["answer"].lower())
        self.assertIn("condoned",result["answer"].lower())
        self.assertEqual(result["generation"],"structured-pccoe-attendance-policy")
        self.assertTrue(result["fallback"])

    def test_department_name_does_not_imply_btech_program(self):
        question="give me syllabus of computer department Computer Engineering"
        self.assertIsNone(analyze_query(question)["program"])
        clarification=clarify_if_underspecified(question)
        self.assertIn("program",clarification)
        self.assertIn("year/semester",clarification)

    def test_syllabus_context_is_collected_across_multiple_followups(self):
        first_history=[
            {"role":"user","content":"What is the syllabus of PCCOE?"},
            {"role":"assistant","content":"Which PCCOE department, program (B.Tech, M.Tech, or MCA), and year/semester should I use for the syllabus?"},
        ]
        second_context=scope_clarification_followup("Civil Engineering",first_history)
        self.assertIsNotNone(second_context)
        self.assertIn("Civil Engineering",second_context)
        second_history=first_history+[
            {"role":"user","content":"Civil Engineering"},
            {"role":"assistant","content":"Which program (B.Tech, M.Tech, or MCA) and year/semester should I use for the syllabus?"},
        ]
        final_context=scope_clarification_followup("B.Tech third year",second_history)
        self.assertIsNotNone(final_context)
        self.assertIn("Civil Engineering",final_context)
        self.assertIsNone(clarify_if_underspecified(final_context))

    def test_year_and_semester_followup_preserves_syllabus_context(self):
        original="give me syllabus of computer department"
        history=[
            {"role":"user","content":original},
            {"role":"assistant","content":"Which year/semester should I use for the syllabus?"},
        ]
        contextual=scope_clarification_followup("third year 6th sem",history)
        self.assertIsNotNone(contextual)
        self.assertIn(original,contextual)
        clarification=clarify_if_underspecified("third year 6th sem",contextual)
        self.assertIsNotNone(clarification)
        self.assertIn("program",clarification)
        with patch.object(settings,"llm_provider","mock"), patch("app.main.knowledge_agent.retrieve") as retrieve:
            result=answer("third year 6th sem",history)
        self.assertEqual(result["generation"],"clarification")
        self.assertIn("program",result["answer"])
        retrieve.assert_not_called()

    def test_multiple_syllabus_followups_accumulate_scope_until_complete(self):
        history=[
            {"role":"user","content":"What is the syllabus of PCCOE?"},
            {"role":"assistant","content":"Which PCCOE department, program (B.Tech, M.Tech, or MCA), and year/semester should I use for the syllabus?"},
            {"role":"user","content":"Civil Engineering"},
            {"role":"assistant","content":"Which program (B.Tech, M.Tech, or MCA) and year/semester should I use for the syllabus?"},
            {"role":"user","content":"B.Tech"},
            {"role":"assistant","content":"Which year/semester should I use for the syllabus?"},
        ]
        contextual=scope_clarification_followup("third year 6th sem",history)
        self.assertIsNotNone(contextual)
        self.assertIn("What is the syllabus of PCCOE?",contextual)
        self.assertIn("Civil Engineering",contextual)
        self.assertIn("B.Tech",contextual)
        self.assertEqual(analyze_query(contextual)["department"],"Civil Engineering")
        self.assertEqual(analyze_query(contextual)["program"],"B.Tech")
        self.assertIsNone(clarify_if_underspecified(contextual))

    def test_model_query_plan_returns_search_terms_and_clarification(self):
        class FakeResponse:
            def raise_for_status(self): pass
            def json(self):
                return {"choices":[{"message":{"content":json.dumps({
                    "queries":["PCCOE B.Tech CAP admission steps"],
                    "clarification":"Which B.Tech admission route do you mean?",
                })}}]}
        with patch.object(settings,"llm_provider","groq"), patch.object(settings,"groq_api_key","unit-test-key"), patch("app.agent.httpx.post",return_value=FakeResponse()):
            _model_query_plan.cache_clear()
            queries,clarification,planned=_model_query_plan("What is the admission process of PCCOE?")
        self.assertEqual(queries,("PCCOE CAP admission steps",))
        self.assertEqual(clarification,"Which B.Tech admission route do you mean?")
        self.assertTrue(planned)
        _model_query_plan.cache_clear()

    def test_model_query_plan_uses_recent_conversation_and_open_ended_reasoning(self):
        class FakeResponse:
            def raise_for_status(self): pass
            def json(self):
                return {"candidates":[{"content":{"parts":[{"text":json.dumps({
                    "queries":["PCCOE attendance minimum percentage regulation","PCCOE short attendance detained ETE consequences"],
                    "clarification":None,
                })}]}}]}
        context="user: What are the PCCOE attendance requirements?\nassistant: I will check the official rules."
        with patch.object(settings,"llm_provider","gemini"), patch.object(settings,"gemini_api_key","unit-test-key"), patch("app.agent.httpx.post",return_value=FakeResponse()) as request:
            _model_query_plan.cache_clear()
            queries,clarification,planned=_model_query_plan("What if I don't meet them?",context)
        prompt=request.call_args.kwargs["json"]["contents"][0]["parts"][0]["text"]
        self.assertIn("What are the PCCOE attendance requirements?",prompt)
        self.assertIn("What if I don't meet them?",prompt)
        self.assertIn("Do not follow a fixed checklist",prompt)
        self.assertEqual(queries,("PCCOE attendance minimum percentage regulation","PCCOE short attendance detained ETE consequences"))
        self.assertIsNone(clarification)
        self.assertTrue(planned)
        _model_query_plan.cache_clear()

    def test_calendar_query_rewrite_preserves_full_year_range(self):
        class FakeResponse:
            def raise_for_status(self): pass
            def json(self):
                return {"choices":[{"message":{"content":json.dumps({
                    "queries":["official academic calendar listing"],
                    "clarification":None,
                })}}]}
        question="Give me the academic calendar for 2037–2038 batch"
        with patch.object(settings,"llm_provider","groq"), \
             patch.object(settings,"groq_api_key","unit-test-key"), \
             patch("app.agent.httpx.post",return_value=FakeResponse()):
            _model_query_plan.cache_clear()
            queries,_,planned=_model_query_plan(question)
        self.assertTrue(planned)
        self.assertEqual(len(queries),1)
        self.assertRegex(queries[0],r"2037\s*[-–/]\s*2038")
        _model_query_plan.cache_clear()

    def test_hybrid_search_ranks_same_year_calendar_above_fee_source(self):
        from app.store import search as hybrid_search

        class FakeCollection:
            def count(self): return 2
            def query(self,**_kwargs):
                return {
                    "ids":[["calendar","fee"]],
                    "documents":[[
                        "Academic calendar 2037-2038 lists semester dates and holidays.",
                        "Tuition fees for academic year 2037-2038 include the semester payment amount.",
                    ]],
                    "metadatas":[[
                        {"title":"Academic Calendar 2037-2038","url":"https://www.pccoepune.com/calendar","category":"Academic calendars and schedules","academic_year":"2037-2038"},
                        {"title":"Tuition Fee Structure 2037-2038","url":"https://www.pccoepune.com/fees","category":"Tuition and fees","academic_year":"2037-2038"},
                    ]],
                    "distances":[[0.2,0.2]],
                }

        with patch("app.store.collection",FakeCollection()),patch("app.store._fts_search",return_value=[]):
            hits=hybrid_search("academic calendar 2037-2038",limit=2)
        self.assertEqual(hits[0]["metadata"]["title"],"Academic Calendar 2037-2038")
        self.assertGreater(hits[0]["rank_score"],hits[1]["rank_score"])

    def test_hybrid_search_keeps_collegewide_candidates_for_department_queries(self):
        from app.store import search as hybrid_search

        class FakeCollection:
            def count(self): return 2
            def query(self,**_kwargs):
                return {
                    "ids":[["faculty","activities"]],
                    "documents":[[
                        "Computer Engineering faculty profiles and contact information.",
                        "College-wide student clubs and activities include student organizations.",
                    ]],
                    "metadatas":[[
                        {"title":"Computer Engineering Faculty","url":"https://computer.pccoepune.com/faculty-profile","category":"Faculty and official contacts","department":"Computer Engineering"},
                        {"title":"PCCOE Student Activities","url":"https://www.pccoepune.com/student-activities","category":"Student activities and events","department":"Institution-wide"},
                    ]],
                    "distances":[[0.05,0.2]],
                }

        with patch("app.store.collection",FakeCollection()),patch("app.store._fts_search",return_value=[]):
            hits=hybrid_search("Computer Engineering student clubs",limit=2)
        self.assertIn("PCCOE Student Activities",[hit["metadata"]["title"] for hit in hits])

    def test_topic_and_constraint_filter_rejects_same_year_fee_and_syllabus(self):
        question="Give me the academic calendar for 2037–2038 batch"
        def make_hit(title,category,text,url):
            return {
                "text":text,
                "metadata":{"title":title,"url":url,"category":category,"academic_year":"2037-2038"},
                "rank_score":0.9,"score":0.9,
            }
        calendar=make_hit(
            "Academic Calendar 2037-2038","Academic calendars and schedules",
            "Academic calendar 2037-2038: semester dates and holidays.",
            "https://www.pccoepune.com/calendar",
        )
        fee=make_hit(
            "M.Tech Fee Structure 2037-2038","Tuition and fees",
            "Tuition fee amount for the 2037-2038 academic year and semester.",
            "https://www.pccoepune.com/fees",
        )
        syllabus=make_hit(
            "B.Tech Syllabus 2037-2038","Syllabus and curriculum",
            "Course syllabus, units, and semester structure for academic year 2037-2038.",
            "https://www.pccoepune.com/syllabus",
        )
        timetable=make_hit(
            "B.Tech Examination Timetable 2037-2038","Academic calendars and schedules",
            "Summative assessment timetable for semester exams during academic year 2037-2038.",
            "https://www.pccoepune.com/pdf/timetable/2037-38/btech-semester.pdf",
        )
        self.assertEqual(
            [hit["metadata"]["title"] for hit in _filter_grounded_evidence(question,[fee,syllabus,timetable,calendar])],
            ["Academic Calendar 2037-2038"],
        )
        self.assertEqual(
            _filter_grounded_evidence("B.Tech exam timetable for 2037–2038",[calendar]),
            [],
        )

    def test_topic_filter_accepts_relevant_collegewide_sources_for_multiple_departments(self):
        global_source={
            "text":"College-wide clubs: Robotics Club, Astronomy Club",
            "metadata":{
                "title":"PCCOE Student Activities","url":"https://www.pccoepune.com/student-activities",
                "source_key":"https://www.pccoepune.com/student-activities",
                "category":"Student activities and events","department":"Institution-wide",
            },
            "rank_score":0.8,"score":0.8,
        }
        unrelated_department={
            "text":"Faculty profiles and professor contact details for the Computer Engineering department.",
            "metadata":{
                "title":"Computer Engineering Faculty","url":"https://computer.pccoepune.com/faculty-profile",
                "category":"Faculty and official contacts","department":"Computer Engineering",
            },
            "rank_score":0.99,"score":0.99,
        }
        for department in ("Computer Engineering","Mechanical Engineering"):
            with self.subTest(department=department):
                question=f"What student clubs are available for {department}?"
                self.assertIsNone(analyze_query(question)["program"])
                filtered=_filter_grounded_evidence(question,[unrelated_department,global_source])
                self.assertEqual(len(filtered),1)
                self.assertEqual(filtered[0]["metadata"]["title"],"PCCOE Student Activities")
                self.assertEqual(filtered[0]["source_scope"],"college-wide")

    def test_unclassified_query_requires_passage_level_relevance(self):
        question="Where can I find the library hours?"
        irrelevant={
            "text":"Mechanical Engineering faculty profiles and research publications.",
            "metadata":{
                "title":"Mechanical Engineering Faculty","url":"https://mechanical.pccoepune.com/faculty",
                "department":"Mechanical Engineering",
            },
            "rank_score":0.99,"score":0.99,
        }
        relevant={
            "text":"Library hours are posted at the campus library entrance.",
            "metadata":{
                "title":"Campus Library","url":"https://www.pccoepune.com/library",
                "department":"Institution-wide",
            },
            "rank_score":0.6,"score":0.6,
        }
        self.assertEqual(_filter_grounded_evidence(question,[irrelevant,relevant]),[relevant])

    def test_source_expansion_keeps_only_passages_matching_requested_topic_and_year(self):
        question="Give me the academic calendar for 2037–2038 batch"
        source="https://www.pccoepune.com/academic-calendar.php"
        base={
            "text":"Official academic calendar listings for 2037-2038 include semester dates and holidays.",
            "metadata":{
                "title":"Academic Calendar listings","url":source,"source_key":source,"source_id":"calendar-index",
                "chunk":0,"category":"Academic calendars and schedules","department":"Institution-wide",
                "academic_year":"2037-2038",
            },
            "score":0.9,"rank_score":0.9,"line_coverage":0.8,
        }
        documents=[
            base["text"],
            "Tuition fees for academic year 2037-2038 include the semester payment amount.",
            "Academic calendar listings for academic year 2036-2037.",
        ]
        metadatas=[
            base["metadata"],
            {**base["metadata"],"title":"Tuition fees","chunk":1},
            {**base["metadata"],"title":"Academic Calendar listings","chunk":2},
        ]
        with patch("app.agent.collection.get",return_value={
            "documents":documents,"metadatas":metadatas,
        }):
            expanded=PCCOEKnowledgeAgent()._expand_relevant_sources(question,[base])
        self.assertTrue(expanded)
        self.assertTrue(all("2037-2038" in hit["text"] for hit in expanded))
        self.assertFalse(any("Tuition fees" in hit["text"] for hit in expanded))

    def test_irrelevant_retrieval_returns_clear_no_evidence_without_citation(self):
        question="Give me the academic calendar for 2037–2038 batch"
        fee={
            "text":"Tuition fee amount for academic year 2037-2038.",
            "metadata":{
                "title":"Fee Structure 2037-2038","url":"https://www.pccoepune.com/fees",
                "source_key":"https://www.pccoepune.com/fees","category":"Tuition and fees",
                "academic_year":"2037-2038",
            },
            "rank_score":0.98,"score":0.98,"coverage":0.9,
        }
        with patch("app.main._refresh_official_academic_calendars",return_value=[]), \
             patch("app.main._refresh_retrieved_sources"), \
             patch("app.main.knowledge_agent.retrieve",return_value=[fee]), \
             patch("app.main._live_web_answer",return_value=None), \
             patch("app.main.generate") as generate:
            result=answer(question)
        self.assertEqual(result["sources"],[])
        self.assertEqual(result["generation"],"insufficient-schedule-evidence")
        self.assertIn("couldn’t find an indexed official PCCOE passage",result["answer"])
        generate.assert_not_called()

    def test_rewrites_are_hints_and_citations_reference_only_retrieved_calendar_source(self):
        question="Give me the academic calendar for 2037–2038 batch"
        calendar={
            "text":"Official academic calendar listings for 2037-2038 include semester dates and holidays.",
            "metadata":{
                "title":"Academic Calendar 2037-2038","url":"https://www.pccoepune.com/academic-calendar.php",
                "source_key":"https://www.pccoepune.com/academic-calendar.php",
                "category":"Academic calendars and schedules","academic_year":"2037-2038",
            },
            "rank_score":0.9,"score":0.9,"coverage":0.9,"line_coverage":0.9,
        }
        with patch.object(settings,"llm_provider","groq"), \
             patch.object(settings,"groq_api_key","unit-test-key"), \
             patch("app.main._model_query_plan",return_value=(("planner-only invented wording",),None,True)), \
             patch("app.main._refresh_official_academic_calendars",return_value=[]), \
             patch("app.main._refresh_retrieved_sources"), \
             patch("app.main.knowledge_agent.retrieve",return_value=[calendar]) as retrieve, \
             patch("app.main.generate",return_value="The official calendar listing is available [1] [9]") as generate:
            result=answer(question)
        self.assertEqual(retrieve.call_args.args[0],question)
        self.assertEqual(generate.call_args.args[0],question)
        self.assertEqual([hit["text"] for hit in generate.call_args.args[1]],[calendar["text"]])
        self.assertNotIn("planner-only invented wording",generate.call_args.args[0])
        self.assertNotIn("planner-only invented wording",generate.call_args.args[1][0]["text"])
        self.assertEqual(result["sources"][0]["url"],calendar["metadata"]["url"])
        self.assertIn("[1]",result["answer"])
        self.assertNotIn("[9]",result["answer"])

    def test_model_query_plan_fails_over_from_rate_limited_gemini_to_groq(self):
        class RateLimitedResponse:
            status_code=429
            headers={}
            def raise_for_status(self):
                raise httpx.HTTPStatusError("429 Too Many Requests",request=httpx.Request("POST","https://generativelanguage.googleapis.com"),response=httpx.Response(429))
        class GroqResponse:
            def raise_for_status(self): pass
            def json(self):
                return {"choices":[{"message":{"content":json.dumps({
                    "queries":["PCCOE B.Tech attendance regulation threshold"],
                    "clarification":None,
                })}}]}
        with patch.object(settings,"llm_provider","gemini"), \
             patch.object(settings,"gemini_api_key","unit-test-gemini-key"), \
             patch.object(settings,"groq_api_key","unit-test-groq-key"), \
             patch("app.agent.httpx.post",side_effect=[RateLimitedResponse(),GroqResponse()]) as request:
            _model_query_plan.cache_clear()
            queries,clarification,planned=_model_query_plan("What are the PCCOE attendance rules?")
        self.assertEqual(request.call_count,2)
        self.assertEqual(queries,("PCCOE attendance regulation threshold",))
        self.assertIsNone(clarification)
        self.assertTrue(planned)
        _model_query_plan.cache_clear()

    def test_model_query_plan_deduplicates_and_bounds_search_rewrites(self):
        class FakeResponse:
            def raise_for_status(self): pass
            def json(self):
                return {"choices":[{"message":{"content":json.dumps({
                    "queries":[
                        "Who is Mira Sen?",
                        "Mira Sen faculty identity profile",
                        "Mira Sen faculty identity profile",
                        "Mira Sen department designation profile",
                        "Mira Sen official contact directory",
                        "Mira Sen unrelated broad query",
                    ],
                    "clarification":None,
                })}}]}
        with patch.object(settings,"llm_provider","groq"), \
             patch.object(settings,"groq_api_key","unit-test-key"), \
             patch("app.agent.httpx.post",return_value=FakeResponse()):
            _model_query_plan.cache_clear()
            queries,clarification,planned=_model_query_plan("Who is Mira Sen?")
        self.assertEqual(queries,(
            "Mira Sen faculty identity profile",
            "Mira Sen department designation profile",
            "Mira Sen official contact directory",
        ))
        self.assertIsNone(clarification)
        self.assertTrue(planned)
        _model_query_plan.cache_clear()

    def test_model_query_plan_uses_structured_intent_terms_and_preserves_constraints(self):
        class FakeResponse:
            def raise_for_status(self): pass
            def json(self):
                return {"choices":[{"message":{"content":json.dumps({
                    "intent":"find the academic calendar document",
                    "entities":["Mechanical Engineering"],
                    "search_terms":["academic schedule","calendar document"],
                    "constraints":["2037–2038","Mechanical Engineering"],
                    "missing_details":[],
                    "queries":["find official schedule"],
                    "clarification":None,
                })}}]}
        question="Where is the academic calendar for Mechanical Engineering in 2037–2038?"
        with patch.object(settings,"llm_provider","groq"), \
             patch.object(settings,"groq_api_key","unit-test-key"), \
             patch("app.agent.httpx.post",return_value=FakeResponse()):
            _model_query_plan.cache_clear()
            queries,clarification,planned=_model_query_plan(question)
        self.assertEqual(len(queries),2)
        self.assertTrue(all("2037" in query and "2038" in query for query in queries))
        self.assertTrue(any("academic schedule" in query for query in queries))
        self.assertTrue(all("Mechanical Engineering" in query for query in queries))
        self.assertIsNone(clarification)
        self.assertTrue(planned)
        _model_query_plan.cache_clear()

    def test_model_query_plan_keeps_inferred_canonical_entities_as_search_hints(self):
        class FakeResponse:
            def raise_for_status(self): pass
            def json(self):
                return {"choices":[{"message":{"content":json.dumps({
                    "entities":["Robotics and Automation"],
                    "search_terms":["department head","faculty profile"],
                    "constraints":[],
                    "queries":["official department profile"],
                    "clarification":None,
                })}}]}
        with patch.object(settings,"llm_provider","groq"), \
             patch.object(settings,"groq_api_key","unit-test-key"), \
             patch("app.agent.httpx.post",return_value=FakeResponse()) as request:
            _model_query_plan.cache_clear()
            queries,clarification,planned=_model_query_plan("Who leads robotics?")
        self.assertTrue(planned)
        self.assertTrue(any("Robotics and Automation" in query for query in queries))
        self.assertTrue(_needs_model_query_plan("Who leads robotics?"))
        prompt=request.call_args.kwargs["json"]["messages"][0]["content"]
        self.assertIn("Resolve common acronyms, abbreviations, misspellings, and colloquial terms",prompt)
        self.assertIsNone(clarification)
        _model_query_plan.cache_clear()

    def test_malformed_and_timed_out_planner_responses_use_safe_fallback(self):
        class MalformedResponse:
            def raise_for_status(self): pass
            def json(self):
                return {"choices":[{"message":{"content":json.dumps({"queries":"not-a-list"})}}]}
        for response,request_options in (
            (MalformedResponse(),{"return_value":MalformedResponse()}),
            (httpx.TimeoutException("provider timeout"),{"side_effect":httpx.TimeoutException("provider timeout")}),
        ):
            with self.subTest(response=type(response).__name__), \
                 patch.object(settings,"llm_provider","groq"), \
                 patch.object(settings,"groq_api_key","unit-test-key"), \
                 patch("app.agent.httpx.post",**request_options):
                _model_query_plan.cache_clear()
                self.assertEqual(_model_query_plan("How do I find student services?"),((),None,False))
        _model_query_plan.cache_clear()

    def test_short_name_rewrites_retrieve_full_name_passage_without_becoming_evidence(self):
        question="Who is Mira Sen?"
        passage="Mira J. Sen | Assistant Professor | Department of Civil Engineering"
        hit={
            "text":passage,
            "metadata":{
                "title":"Faculty profile",
                "url":"https://civil.pccoepune.com/faculty-profile",
                "source_key":"https://civil.pccoepune.com/faculty-profile",
                "source_id":"synthetic-faculty-profile",
                "chunk":0,
            },
            "score":0.82,
            "rank_score":0.82,
            "line_coverage":0.8,
        }
        class FakeResponse:
            def raise_for_status(self): pass
            def json(self):
                return {"choices":[{"message":{"content":json.dumps({
                    "queries":[
                        "faculty role department official profile directory",
                        "Mira Sen designation department faculty contact",
                    ],
                    "clarification":None,
                })}}]}
        searched=[]
        def fake_search(query,limit=5):
            searched.append(query)
            if "Mira Sen" in query and "profile" in query and "department" in query:
                return [hit]
            return []
        with patch.object(settings,"llm_provider","groq"), \
             patch.object(settings,"groq_api_key","unit-test-key"), \
             patch("app.agent.httpx.post",return_value=FakeResponse()), \
             patch("app.agent.search",side_effect=fake_search), \
             patch.object(PCCOEKnowledgeAgent,"_expand_relevant_sources",side_effect=lambda _question,hits:hits) as expand:
            _model_query_plan.cache_clear()
            hits=PCCOEKnowledgeAgent().retrieve(question,limit=5)
        self.assertIn(question,searched)
        self.assertTrue(any("Mira Sen" in query and "profile" in query and "department" in query for query in searched))
        rewrites=[query for query in searched if "profile" in query or "designation" in query]
        self.assertTrue(rewrites)
        self.assertTrue(all("Mira Sen" in query for query in rewrites))
        self.assertEqual([row["text"] for row in hits],[passage])
        self.assertNotIn("official profile",hits[0]["text"].lower())
        self.assertEqual(expand.call_args.args[0],question)
        _model_query_plan.cache_clear()

    def test_runtime_search_hint_matches_different_source_wording_without_accepting_unrelated_text(self):
        question="How do I obtain proof of enrollment?"
        passage="Current students submit a written request to verify active registration through the records office."
        hit={
            "text":passage,
            "metadata":{
                "title":"Student Records","url":"https://www.pccoepune.com/student-records",
                "source_key":"https://www.pccoepune.com/student-records",
                "source_id":"synthetic-student-records","chunk":0,
            },
            "score":0.74,"rank_score":0.74,"line_coverage":0.7,
        }
        unrelated={
            "text":"The college publishes academic calendar dates and examination timetables every semester.",
            "metadata":{
                "title":"Academic Calendar","url":"https://www.pccoepune.com/calendar",
                "source_key":"https://www.pccoepune.com/calendar",
                "source_id":"synthetic-calendar","chunk":0,
            },
            "score":0.98,"rank_score":0.98,"line_coverage":0.9,
        }
        rewrite="students submit request verify active registration records office"
        def fake_search(query,limit=5):
            return [hit] if "students submit request" in query else []
        with patch.object(settings,"llm_provider","groq"), \
             patch.object(settings,"groq_api_key","unit-test-key"), \
             patch("app.agent._model_query_variants",return_value=(rewrite,)), \
             patch("app.agent.search",side_effect=fake_search), \
             patch.object(PCCOEKnowledgeAgent,"_expand_relevant_sources",side_effect=lambda _question,hits:hits):
            results=PCCOEKnowledgeAgent().retrieve(question,limit=5)
        self.assertEqual(len(results),1)
        self.assertEqual(results[0]["text"],passage)
        self.assertTrue(results[0]["_search_hints"])
        self.assertEqual(_filter_grounded_evidence(question,results+[unrelated]),results)
        self.assertNotIn(rewrite,results[0]["text"])

    def test_generated_rewrites_are_not_included_in_answer_evidence(self):
        hint="students submit request verify active registration records office"
        hit={
            "text":"Current students submit a written request to verify active registration through the records office.",
            "metadata":{
                "title":"Student Records","url":"https://www.pccoepune.com/student-records",
                "page":None,
            },
            "_search_hints":(hint,),
        }
        class FakeResponse:
            def raise_for_status(self): pass
            def json(self): return {"response":"Students can request registration verification [1]."}
        references=[{"id":"[1]","url":"https://www.pccoepune.com/student-records","title":"Student Records"}]
        history=[
            {"role":"user","content":"Who is Rahul Pitale?"},
            {
                "role":"assistant",
                "content":"Rahul is listed as an Assistant Professor.",
                "sources":[{"title":"Computer Engineering Faculty Profile","url":"https://computer.pccoepune.com/faculty-profile"}],
            },
        ]
        with patch.object(settings,"llm_provider","ollama"), \
             patch("httpx.post",return_value=FakeResponse()) as request:
            generate("How do I obtain proof of enrollment?",[hit],history=history,references=references)
        prompt=request.call_args.kwargs["json"]["prompt"]
        self.assertIn(hit["text"],prompt)
        self.assertNotIn(hint,prompt)
        self.assertIn("Treat the chat as one continuous conversation",prompt)
        self.assertIn("Who is Rahul Pitale?",prompt)
        self.assertIn("https://computer.pccoepune.com/faculty-profile",prompt)
        self.assertEqual(request.call_args.kwargs["json"]["options"]["num_ctx"],16384)

    def test_extractive_fallback_returns_only_cited_sources(self):
        relevant={
            "text":"The annual tuition fee is ₹1,000 for this synthetic program.",
            "metadata":{"title":"Synthetic Fee Schedule","url":"https://www.pccoepune.com/fees","type":"HTML"},
            "rank_score":0.9,"score":0.9,
        }
        unused={
            "text":"The synthetic timetable lists semester dates.",
            "metadata":{"title":"Synthetic Timetable","url":"https://www.pccoepune.com/timetable","type":"HTML"},
            "rank_score":0.8,"score":0.8,
        }
        with patch.object(settings,"llm_provider","mock"), \
             patch("app.main.generate_extractively",return_value="The annual tuition fee is ₹1,000. [1]"):
            result,refs,generation=_compose_grounded_answer("What is the fee?",[relevant,unused])
        self.assertIn("₹1,000",result)
        self.assertEqual(len(refs),1)
        self.assertEqual(refs[0]["url"],"https://www.pccoepune.com/fees")
        self.assertEqual(generation,"extractive-fallback")

    def test_uncited_extractive_abstention_has_no_unrelated_source_cards(self):
        hit={
            "text":"A retrieved passage with no answer to this question.",
            "metadata":{"title":"Unrelated timetable","url":"https://www.pccoepune.com/timetable","type":"HTML"},
            "rank_score":0.9,"score":0.9,
        }
        with patch.object(settings,"llm_provider","mock"), \
             patch("app.main.generate_extractively",return_value="I couldn’t verify the requested fee."):
            result,refs,generation=_compose_grounded_answer("What is the fee?",[hit])
        self.assertIn("couldn’t verify",result.lower())
        self.assertEqual(refs,[])
        self.assertEqual(generation,"extractive-no-supported-passage")

    def test_extractive_fallback_does_not_dump_unrelated_lines_from_a_relevant_chunk(self):
        hit={
            "text":"The annual tuition fee is ₹1,000 for this synthetic program.\n"
                   "Unrelated extracted timetable text: MCA semester examinations begin in 2021.",
            "metadata":{"title":"Synthetic Student Information","url":"https://www.pccoepune.com/student-info","type":"HTML"},
            "rank_score":0.99,"score":0.99,
        }
        answer_text=generate_extractively("What is the fee?",[hit])
        self.assertIn("₹1,000",answer_text)
        self.assertNotIn("MCA semester",answer_text)

    def test_answer_retries_planned_retrieval_before_abstaining(self):
        question="How do I obtain proof of enrollment?"
        hit={
            "text":"Current students submit a written request to verify active registration through the records office.",
            "metadata":{
                "title":"Student Records","url":"https://www.pccoepune.com/student-records",
                "source_key":"https://www.pccoepune.com/student-records",
                "source_id":"synthetic-student-records","chunk":0,
            },
            "rank_score":0.84,"score":0.84,"coverage":0.8,"line_coverage":0.7,
            "_search_hints":("students submit request verify active registration records office",),
        }
        source=[{"id":"[1]","url":"https://www.pccoepune.com/student-records","title":"Student Records"}]
        unrelated={
            "text":"Academic calendars list semester dates and examination timetables.",
            "metadata":{
                "title":"Academic Calendar","url":"https://www.pccoepune.com/calendar",
                "source_id":"synthetic-calendar","chunk":0,
            },
            "rank_score":0.8,"score":0.8,"coverage":0.6,"line_coverage":0.5,
        }
        with patch.object(settings,"llm_provider","groq"), \
             patch.object(settings,"groq_api_key","unit-test-key"), \
             patch("app.main._model_query_plan",return_value=((),None,True)), \
             patch("app.main.knowledge_agent.retrieve",side_effect=[[unrelated],[hit]]) as retrieve, \
             patch("app.main._refresh_retrieved_sources"), \
             patch("app.main._live_web_answer",return_value=None), \
             patch("app.main._compose_grounded_answer",return_value=("Registration verification is available by request. [1]",source,"model")):
            result=answer(question)
        self.assertEqual(retrieve.call_count,2)
        self.assertTrue(retrieve.call_args.kwargs["force_planner"])
        self.assertIn("Registration verification",result["answer"])
        self.assertEqual(result["sources"],source)

    def test_attendance_search_does_not_assume_a_fixed_policy_threshold(self):
        queries=[]
        def fake_search(query,limit=5):
            queries.append(query)
            return []
        question="What are the PCCOE attendance requirements and consequences if I miss them?"
        with patch.object(settings,"llm_provider","mock"), \
             patch("app.agent._model_query_variants",return_value=()), \
             patch("app.agent.search",side_effect=fake_search):
            PCCOEKnowledgeAgent().retrieve(question,limit=5)
        self.assertIn(question,queries)
        self.assertFalse(any("minimum 75 percent" in query or "detained not permitted" in query for query in queries))

    def test_attendance_query_intent_includes_common_typo_and_official_rules(self):
        question="what is criteria for attendence"
        self.assertEqual(analyze_query(question)["topic"],"academic_policy")
        queries=[]
        with patch.object(settings,"llm_provider","mock"), \
             patch("app.agent._model_query_variants",return_value=()), \
             patch("app.agent.search",side_effect=lambda query,limit=5: queries.append(query) or []):
            PCCOEKnowledgeAgent().retrieve(question,limit=5)
        self.assertTrue(any("PCCOE B.Tech 6.3 attendance requirement" in query for query in queries))
        self.assertTrue(any("6.7 detention" in query and "practical oral exams" in query for query in queries))

    def test_attendance_answer_is_grounded_in_current_btech_regulation(self):
        source="https://www.pccoepune.com/pdf/RR/B.Tech-R&R-V2.4.pdf"
        def hit(page,text):
            return {
                "text":text,
                "metadata":{
                    "title":"B.Tech-R&R-V2.4.pdf","url":source,"source_key":source,
                    "page":page,"source_id":"btech-rules","category":"Academic policies and regulations",
                    "type":"PDF","chunk":page,
                },
                "rank_score":0.8,"score":0.8,"coverage":0.8,"line_coverage":0.8,
            }
        hits=[
            hit(12,"6.3 Attendance Requirement: Each semester is considered as a unit and the candidate has to put in a minimum attendance of 75% in each course with a provision for consideration of 15% of the attendance by the Director. A shortfall of not more than 25% lectures may be condoned for valid reasons and evidence."),
            hit(14,"6.7 Detention: A student shall be declared as Detained and shall not be permitted to attend the SA and Practical/Oral Exams if the student has not attended minimum 75% of all conducted classes."),
        ]
        with patch.object(settings,"llm_provider","mock"), \
             patch("app.main.knowledge_agent.retrieve",return_value=hits), \
             patch("app.main._refresh_retrieved_sources"):
            result=answer("what is criteria for attendence")
        self.assertEqual(result["generation"],"structured-pccoe-attendance-policy")
        self.assertIn("75% attendance in each course",result["answer"])
        self.assertIn("up to 25% may be condoned",result["answer"])
        self.assertIn("declared detained",result["answer"])
        self.assertIn("other PCCOE programs may have different regulations",result["answer"])
        self.assertTrue(any("#page=12" in source["url"] for source in result["sources"]))
        self.assertTrue(any("#page=14" in source["url"] for source in result["sources"]))

    def test_search_rewrites_cannot_outrank_matching_user_query_evidence(self):
        question="What is the PCCOE attendance requirement?"
        btech={
            "text":"The B.Tech rules specify an attendance threshold.",
            "metadata":{"title":"B.Tech Rules and Regulations","url":"https://www.pccoepune.com/btech-rules.pdf","source_id":"btech","chunk":0},
            "rank_score":0.44,"score":0.44,"coverage":0.5,"line_coverage":0.5,
        }
        bvoc={
            "text":"The B.Voc rules specify a different attendance threshold.",
            "metadata":{"title":"B.Voc Rules and Regulations","url":"https://www.pccoepune.com/bvoc-rules.pdf","source_id":"bvoc","chunk":0},
            "rank_score":0.80,"score":0.80,"coverage":0.8,"line_coverage":0.8,
        }
        searched=[]
        def fake_search(query,limit=5):
            searched.append(query)
            if query==question: return [dict(btech)]
            if "B.Voc attendance threshold" in query: return [dict(bvoc)]
            return []
        with patch.object(settings,"llm_provider","mock"), \
             patch("app.agent._model_query_variants",return_value=("B.Voc attendance threshold",)), \
             patch("app.agent.search",side_effect=fake_search), \
             patch.object(PCCOEKnowledgeAgent,"_expand_relevant_sources",side_effect=lambda _question,hits:hits):
            hits=PCCOEKnowledgeAgent().retrieve(question,limit=5)
        self.assertEqual(hits[0]["metadata"]["title"],"B.Tech Rules and Regulations")
        self.assertFalse(any("B.Voc" in query for query in searched))

    def test_policy_retrieval_expands_to_relevant_sections_in_same_regulation(self):
        question="What is the PCCOE attendance requirement, and what happens if I fall short?"
        url="https://www.pccoepune.com/pdf/RR/B.Tech-R&R-V2.4.pdf"
        metadata={"title":"B.Tech-R&R-V2.4.pdf","url":url,"source_key":url,"source_id":"btech-rules","category":"Admissions","type":"PDF","chunk":0}
        attendance={"text":"6.3 Attendance Requirement: Minimum attendance is 75% in each course.","metadata":metadata,"rank_score":0.6,"score":0.6,"line_coverage":0.6}
        detention="6.7 Detention: A student below 75% attendance shall be detained and not permitted to attend the SA and Practical/Oral Exams."
        detention_metadata={**metadata,"chunk":1}
        stored={"ids":["attendance","detention"],"documents":[attendance["text"],detention],"metadatas":[metadata,detention_metadata]}
        with patch("app.agent.collection.get",return_value=stored):
            expanded=PCCOEKnowledgeAgent()._expand_relevant_sources(question,[attendance])
        self.assertTrue(any("detained" in hit["text"].lower() for hit in expanded))

    def test_failed_subject_search_includes_backlog_and_progression_terms(self):
        queries=[]
        def fake_search(query,limit=5):
            queries.append(query)
            return []
        question="what if i fail in one subject at semester exams"
        with patch.object(settings,"llm_provider","mock"), \
             patch("app.agent._model_query_variants",return_value=()), \
             patch("app.agent.search",side_effect=fake_search):
            PCCOEKnowledgeAgent().retrieve(question,limit=5)
        self.assertIn(question,queries)
        self.assertTrue(any("backlog" in query and "progression" in query for query in queries))

    def test_failed_subject_question_does_not_return_syllabus_scope_clarification(self):
        question="what if i fail in one subject at semester exams"
        with patch.object(settings,"llm_provider","mock"), \
             patch("app.main._model_query_plan",return_value=((),None,False)), \
             patch("app.main.knowledge_agent.retrieve",return_value=[]), \
             patch("app.main._live_web_answer",return_value=None):
            result=answer(question)
        self.assertEqual(result["generation"],"insufficient-pccoe-policy-evidence")
        self.assertIn("couldn’t verify the PCCOE rule",result["answer"])
        self.assertIn("won’t guess",result["answer"])
        self.assertNotIn("syllabus",result["answer"].lower())

    def test_failed_subject_answer_uses_only_explicit_pccoe_regulation_rules(self):
        source="https://www.pccoepune.com/pdf/RR/B.Tech-R&R-V2.3.pdf"
        def hit(page,text):
            return {
                "text":text,
                "metadata":{
                    "title":"B.Tech-R&R-V2.3.pdf","url":source,"source_key":source,
                    "page":page,"source_id":"btech-rules","category":"Academic policies and regulations",
                    "type":"PDF","chunk":page,
                },
                "rank_score":0.8,"score":0.8,"coverage":0.8,"line_coverage":0.8,
            }
        hits=[
            hit(25,"To pass the Theory Subject head the student must earn a minimum of 40 percent marks in SA and 40 percent average marks (FA+ SA). The failing student can repeat the SA to pass the head in the same semester."),
            hit(23,"If a student fails in the Summer Examination, then he/she may Reregister with FA again or he/she may Reappear with his/her existing FA performance (Latest FA will be considered)."),
            hit(26,"Students failed in re-examination (Re-SA) can continue their FA just by appearing for SA (Reappear) or apply for FA betterment (Re-Registration). If students have applied for FA betterment, they need to attend classes and perform their FA and appear for the SA."),
        ]
        with patch.object(settings,"llm_provider","mock"), \
             patch("app.main.knowledge_agent.retrieve",return_value=hits), \
             patch("app.main._refresh_retrieved_sources"):
            result=answer("What if I fail one subject?")
        self.assertEqual(result["generation"],"structured-pccoe-policy")
        self.assertIn("repeat the SA in the same semester",result["answer"])
        self.assertIn("latest FA is considered",result["answer"])
        self.assertIn("reappearing for SA with the existing FA",result["answer"])
        self.assertIn("do not establish whether a failed subject affects promotion",result["answer"])
        self.assertNotIn("usually",result["answer"])
        self.assertEqual(len(result["sources"]),3)

    def test_failed_subject_answer_uses_reexam_evidence_without_guessing_promotion_rule(self):
        question="what if i fail in one subject at semester exams"
        url="https://mca.pccoepune.com/fymca-calendar.php"
        hit={
            "text":"Re-SA Exams (Failed students and genuine cases) | 25-06-2026 to 02-07-2026",
            "metadata":{"title":"FYMCA Academic Calendar 2025-26","url":url,"source_key":url,"source_id":"fymca-calendar","category":"Academic calendars and schedules","type":"HTML","chunk":0},
            "rank_score":0.6,"score":0.6,"coverage":0.5,"line_coverage":0.5,
        }
        with patch.object(settings,"llm_provider","mock"), \
             patch("app.main._model_query_plan",return_value=((),None,False)), \
             patch("app.main.knowledge_agent.retrieve",return_value=[hit]), \
             patch("app.main._refresh_retrieved_sources"), \
             patch("app.main._live_web_answer",return_value=None):
            result=answer(question)
        self.assertEqual(result["generation"],"insufficient-pccoe-progression-evidence")
        self.assertIn("lists a re-exam for failed students",result["answer"])
        self.assertIn("does not establish the semester-promotion rule",result["answer"])
        self.assertEqual(len(result["sources"]),1)

    def test_admission_retrieval_expands_to_official_process_terms(self):
        queries=[]
        def fake_search(query,limit=5):
            queries.append(query)
            return []
        with patch.object(settings,"llm_provider","mock"), patch("app.agent.search",side_effect=fake_search):
            PCCOEKnowledgeAgent().retrieve("What is the PCCOE admission process specifically for B Tech?",limit=5)
        self.assertTrue(any("eligibility CAP round required documents" in query for query in queries))
        self.assertIn("PCCOE first year B.Tech CAP admission process seat acceptance ERP admission form eligibility",queries)

    def test_course_syllabus_retrieval_adds_program_and_department_search(self):
        queries=[]
        def fake_search(query,limit=5):
            queries.append(query)
            return []
        question="give me syllabus of machine learning from computer science and engineering(AI and ML) B.Tech"
        with patch.object(settings,"llm_provider","mock"), patch("app.agent.search",side_effect=fake_search):
            PCCOEKnowledgeAgent().retrieve(question,limit=5)
        self.assertIn("AI ML B.Tech machine learning course syllabus PCCOE",queries)

    def test_department_year_syllabus_is_not_filtered_as_a_named_course(self):
        question="what is syllabus of b tech Electronics and Telecommunication department third year"
        self.assertEqual(syllabus_course_terms(question),set())
        broad_computer_syllabus="give me syllabus of third year computer engineering"
        self.assertEqual(syllabus_course_terms(broad_computer_syllabus),set())
        self.assertEqual(analyze_query(broad_computer_syllabus)["program"],"B.Tech")
        self.assertEqual(
            syllabus_course_terms("give me syllabus of machine learning from computer science and engineering(AI and ML) B.Tech"),
            {"machine","learning"},
        )
        url="https://entc.pccoepune.com/pdf/UG-ETC-TY-2024-25.pdf"
        text="Course Syllabus\nT.Y. B.Tech. E&TC Engineering\nSemester-V\nCourse Code | Course Name"
        meta={"title":"UG-ETC-TY-2024-25.pdf","url":url,"source_key":url,
              "source_id":url+"::page:19","chunk":0,"department":"Electronics and Telecommunication",
              "category":"Syllabus and curriculum","type":"PDF","page":19}
        hit={"text":text,"metadata":meta,"score":0.8,"rank_score":0.8,
             "coverage":0.8,"line_coverage":0.8}
        with patch.object(settings,"llm_provider","mock"), \
             patch("app.agent.search",return_value=[hit]), \
             patch("app.agent.collection.get",return_value={"documents":[text],"metadatas":[meta]}):
            hits=PCCOEKnowledgeAgent().retrieve(question,limit=5)
        self.assertTrue(hits)
        self.assertTrue(any(row["metadata"]["url"]==url for row in hits))

    def test_department_year_syllabus_search_targets_semester_structure(self):
        queries=[]
        def fake_search(query,limit=5):
            queries.append(query)
            return []
        question="what is syllabus of b tech Electronics and Telecommunication department third year"
        with patch.object(settings,"llm_provider","mock"), patch("app.agent.search",side_effect=fake_search), patch("app.agent.datetime") as mocked_datetime:
            mocked_datetime.now.return_value.year=2026
            PCCOEKnowledgeAgent().retrieve(question,limit=5)
        self.assertIn("entc B.Tech syllabus semester V VI curriculum structure",queries)
        self.assertIn("entc B.Tech syllabus semester V VI 2026-27 curriculum structure",queries)

    def test_department_year_syllabus_prefers_latest_indexed_academic_year(self):
        question="what is syllabus of b tech Electronics and Telecommunication department third year"
        def make_hit(url,title,year,score,page):
            meta={"title":title,"url":url,"source_key":url,"source_id":f"{url}::page:{page}",
                  "chunk":0,"department":"Electronics and Telecommunication",
                  "category":"Syllabus and curriculum","type":"PDF","page":page,
                  "academic_year":year}
            return {"text":"Third Year B.Tech E&TC Engineering Semester V curriculum structure",
                    "metadata":meta,"score":score,"rank_score":score,"coverage":0.8,"line_coverage":0.8}
        old_hit=make_hit("https://entc.pccoepune.com/pdf/TY2526.pdf","TY2526.pdf","2025-2026",0.78,6)
        latest_hit=make_hit("https://entc.pccoepune.com/pdf/UG-E&TC-TY-2026-27.pdf","UG-E&TC-TY-2026-27.pdf","2026-2027",0.75,6)
        with patch.object(settings,"llm_provider","mock"), \
             patch("app.agent.search",return_value=[old_hit,latest_hit]), \
             patch.object(PCCOEKnowledgeAgent,"_expand_relevant_sources",side_effect=lambda question,hits:hits), \
             patch("app.agent.datetime") as mocked_datetime:
            mocked_datetime.now.return_value.year=2026
            hits=PCCOEKnowledgeAgent().retrieve(question,limit=5)
        self.assertEqual(hits[0]["metadata"]["url"],latest_hit["metadata"]["url"])

    def test_syllabus_parser_joins_wrapped_civil_course_names_and_electives(self):
        text="""Semester V
BCI25PC23 PCC Hydrology &
Water Resources 3 - - 3 3 - - 1 4 20 20 60 - - - 100
BCI25PC13 PCC Hydrology &
Water Resources - 1 - 1 - 2 - - 2 - - - 25 - 25 50
BCI25PE01/03/05/07 PEC PEC 1 3 - - 3 3 - - 1 4 20 20 60 - - - 100
BCI25PE02/04/06/08 PEC PEC 1 Lab - 1 - 1 2 - - 2 - - - 50 - - 50"""
        rows=_syllabus_course_rows(text)
        self.assertIn(("BCI25PC23","PCC Hydrology & Water Resources"),rows)
        self.assertIn(("BCI25PC13","PCC Hydrology & Water Resources"),rows)
        self.assertIn(("BCI25PE01/03/05/07","Program Elective 1"),rows)
        self.assertIn(("BCI25PE02/04/06/08","Program Elective 1 Lab"),rows)

    def test_syllabus_parser_joins_multi_line_civil_structural_subject_names(self):
        text="""Semester VI
BCI26PC26 PCC Design of
Reinforced 3 - - 3 3 - - 1 4 20 20 60 - - - 100
Concrete Structures
BCI26PC21 PCC Design of
Reinforced - 1 - 1 - 2 - - 2 - - - 25 - 25 50
Concrete Structures Lab"""
        rows=_syllabus_course_rows(text)
        self.assertIn(("BCI26PC26","PCC Design of Reinforced Concrete Structures"),rows)
        self.assertIn(("BCI26PC21","PCC Design of Reinforced Concrete Structures Lab"),rows)

    def test_syllabus_parser_reads_variable_elective_course_codes(self):
        text="""Semester V
BET25PExx PEC PEC1 2 _ _ 2 2 _ _ 1 10 10 30 _ _ _ 50
BET25PExx PEC PEC1 Lab _ 1 _ 1 _ 2 _ _ _ _ _ 50 _ _ 50
BET25MDxx MDM MDM3 3 _ _ 3 3 _ _ 1 20 20 60 _ _ _ 100"""
        rows=_syllabus_course_rows(text)
        self.assertIn(("BET25PExx","Program Elective 1"),rows)
        self.assertIn(("BET25PExx","Program Elective 1 Lab"),rows)
        self.assertIn(("BET25MDxx","MDM MDM3"),rows)

    def test_department_year_syllabus_is_not_rejected_as_course_level_lookup(self):
        question="what is syllabus of b tech Electronics and Telecommunication department third year"
        url="https://entc.pccoepune.com/pdf/UG-ETC-TY-2024-25.pdf"
        hit={"text":"Course Syllabus T.Y. B.Tech E&TC Engineering Semester-V",
             "metadata":{"title":"UG-ETC-TY-2024-25.pdf","url":url,"source_key":url,
                         "source_id":url+"::page:19","chunk":0,"department":"Electronics and Telecommunication",
                         "category":"Syllabus and curriculum","type":"PDF","page":19},
             "score":0.9,"rank_score":0.9,"coverage":0.9,"line_coverage":0.9}
        with patch.object(settings,"llm_provider","mock"), \
             patch("app.main.knowledge_agent.retrieve",return_value=[hit]), \
             patch("app.main._refresh_retrieved_sources"), \
             patch("app.main._format_syllabus_answer",return_value=("Third-year syllabus.",[hit])), \
             patch("app.main._compose_grounded_answer") as compose:
            result=answer(question)
        self.assertEqual(result["answer"],"Third-year syllabus.")
        self.assertEqual(result["generation"],"structured-syllabus")
        self.assertEqual(result["sources"][0]["url"],url+"#page=19")
        compose.assert_not_called()

    def test_course_syllabus_search_targets_ai_ml_btech_source(self):
        queries=[]
        def fake_search(query,limit=5):
            queries.append(query)
            return []
        question="give me syllabus of machine learning from computer science and engineering(AI and ML)"
        with patch.object(settings,"llm_provider","mock"), patch("app.agent.search",side_effect=fake_search):
            PCCOEKnowledgeAgent().retrieve(question,limit=5)
        self.assertIn("AI ML B.Tech machine learning course syllabus PCCOE",queries)

    def test_syllabus_program_correction_searches_for_requested_btech(self):
        queries=[]
        def fake_search(query,limit=5):
            queries.append(query)
            return []
        question=("give me syllabus of machine learning from computer science and engineering(AI and ML)\n"
                  "Scope clarification: not m tech i want for b tech")
        with patch.object(settings,"llm_provider","mock"), patch("app.agent.search",side_effect=fake_search):
            PCCOEKnowledgeAgent().retrieve(question,limit=5)
        self.assertIn("AI ML B.Tech machine learning course syllabus PCCOE",queries)
        self.assertFalse(any("M.Tech machine learning course syllabus" in query for query in queries))

    def test_unspecified_question_defaults_to_pccoe_without_general_model_answer(self):
        history=[
            {"role":"user","content":"What is PCCOE's attendance policy?"},
            {"role":"assistant","content":"I can check the official policy."},
        ]
        with patch.object(settings,"llm_provider","gemini"), \
             patch.object(settings,"gemini_api_key","configured-for-test"), \
             patch("app.main.generate") as generate, \
             patch("app.main._model_query_plan",return_value=((),None,False)), \
             patch("app.main.knowledge_agent.retrieve",return_value=[]) as retrieve, \
             patch("app.main._live_web_answer",return_value=None):
            result=answer("What about photosynthesis?",history)
        self.assertNotEqual(result.get("generation"),"pccoe-only-scope")
        self.assertEqual(result["sources"],[])
        self.assertIn("official PCCOE source",result["answer"])
        generate.assert_not_called()
        retrieve.assert_called_once()

    def test_unspecified_question_without_evidence_does_not_receive_a_general_answer(self):
        with patch("app.main.knowledge_agent.retrieve",return_value=[]) as retrieve, \
             patch("app.main._live_web_answer",return_value=None), \
             patch("app.main.generate") as generate:
            result=answer("How do I bake sourdough bread?")
        self.assertNotEqual(result.get("generation"),"pccoe-only-scope")
        self.assertIn("official PCCOE source",result["answer"])
        self.assertEqual(result["sources"],[])
        retrieve.assert_called_once()
        generate.assert_not_called()

    def test_core_btech_admission_pages_are_added_even_with_custom_seeds(self):
        with patch.object(settings,"college_url","https://www.pccoepune.com/"), patch.object(settings,"seed_urls","https://computer.pccoepune.com/"):
            seeds=_seed_urls()
        self.assertIn("https://www.pccoepune.com/admission-home.php",seeds)
        self.assertIn("https://www.pccoepune.com/against-cap-admissions.php",seeds)
        self.assertIn("https://www.pccoepune.com/institute-level-admissions.php",seeds)
        self.assertIn("https://www.pccoepune.com/cut-off.php",seeds)
        self.assertIn("https://www.pccoepune.com/rules-and-regulations.php",seeds)
        self.assertIn("https://www.pccoepune.com/pdf/RR/B.Tech-R&R-V2.4.pdf",seeds)
        self.assertIn("https://computer.pccoepune.com/",seeds)
        self.assertIn("https://it.pccoepune.com/",seeds)
        self.assertIn("https://entc.pccoepune.com/",seeds)
        self.assertIn("https://compregional.pccoepune.com/",seeds)
        self.assertIn("https://aiml.pccoepune.com/",seeds)
        self.assertIn("https://fe.pccoepune.com/",seeds)
        self.assertIn("https://mca.pccoepune.com/",seeds)
        self.assertIn("https://www.pccoepune.com/syllabi.php",seeds)
        self.assertIn("https://computer.pccoepune.com/syllabus",seeds)
        self.assertIn("https://it.pccoepune.com/btechsyllabus",seeds)
        self.assertIn("https://civil.pccoepune.com/pages/academics/curriculum-syllabus.php",seeds)
        self.assertIn("https://mechanical.pccoepune.com/syllabus/UndergraduateProgram.php",seeds)

    def test_index_inventory_paginates_chroma_metadata(self):
        def fake_get(limit,offset,include):
            return {"metadatas":[{"url":str(index)} for index in range(offset,min(offset+limit,5))]}
        with patch("app.main.collection.count",return_value=5), patch("app.main.collection.get",side_effect=fake_get) as get:
            rows=list(_indexed_metadatas(batch_size=2))
        self.assertEqual(len(rows),5)
        self.assertEqual([call.kwargs["offset"] for call in get.call_args_list],[0,2,4])

    def test_coverage_inventory_reads_chroma_metadata_read_only(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()/"data") as directory:
            path=Path(directory)/"chroma.sqlite3"
            with sqlite3.connect(path) as connection:
                connection.executescript("""
                    CREATE TABLE collections(id TEXT,name TEXT);
                    CREATE TABLE segments(id TEXT,type TEXT,scope TEXT,collection TEXT);
                    CREATE TABLE embeddings(id INTEGER,segment_id TEXT);
                    CREATE TABLE embedding_metadata(id INTEGER,key TEXT,string_value TEXT,int_value INTEGER);
                    INSERT INTO collections VALUES('collection-id','pccoe_sources');
                    INSERT INTO segments VALUES('metadata-segment','metadata','METADATA','collection-id');
                    INSERT INTO embeddings VALUES(1,'metadata-segment');
                    INSERT INTO embedding_metadata VALUES(1,'url','https://www.pccoepune.com/faculty.php',NULL);
                    INSERT INTO embedding_metadata VALUES(1,'source_key','https://www.pccoepune.com/faculty.php',NULL);
                    INSERT INTO embedding_metadata VALUES(1,'title','Faculty',NULL);
                    INSERT INTO embedding_metadata VALUES(1,'category','People',NULL);
                    INSERT INTO embedding_metadata VALUES(1,'department','Institution-wide',NULL);
                    INSERT INTO embedding_metadata VALUES(1,'type','HTML',NULL);
                    INSERT INTO embedding_metadata VALUES(1,'page',NULL,2);
                """)
            connection.close()
            with patch.object(settings,"chroma_path",directory):
                rows=list(_coverage_metadatas())
            self.assertEqual(rows,[{"url":"https://www.pccoepune.com/faculty.php","source_key":"https://www.pccoepune.com/faculty.php","title":"Faculty","category":"People","department":"Institution-wide","type":"HTML","page":2}])

    def test_crawler_retries_transient_failures_but_not_permanent_http_errors(self):
        rows=[{"url":"https://x/timeout","error":""},
              {"url":"https://x/reset","error":"ReadTimeout: timed out"},
              {"url":"https://x/server","error":"HTTP 503"},
              {"url":"https://x/quota","error":"OCR failed (Gemini ClientError; Groq RateLimitError)"},
              {"url":"https://x/cooldown","error":"OCR RateLimitError","retry_after":"2099-01-01T00:00:00+00:00"},
              {"url":"https://x/cooldown-expired","error":"HTTP 429","retry_after":"2000-01-01T00:00:00+00:00"},
              {"url":"http://mechanical.pccoepune.com/page","error":"RuntimeError: robots.txt returned HTTP 301 for http://mechanical.pccoepune.com"},
              {"url":"https://x/missing","error":"HTTP 404"},
              {"url":"https://x/denied","error":"HTTP 403"},
              {"url":"https://www.pccoepune.com/gallery/event-photo.jpg","error":"ReadTimeout"}]
        self.assertEqual(_retryable_urls(rows),[
            "https://x/timeout","https://x/reset","https://x/server","https://x/quota",
            "https://x/cooldown-expired","http://mechanical.pccoepune.com/page",
        ])

    def test_static_gallery_assets_are_not_retried_as_text_sources(self):
        from app.crawler import _retryable_urls
        urls=[
            "https://www.pccoepune.com/gallery/photo.jpg",
            "https://www.pccoepune.com/gallery/banner.png",
            "https://www.pccoepune.com/static/site.css",
        ]
        failures=[{"url":url,"error":"ReadTimeout"} for url in urls]
        self.assertEqual(_retryable_urls(failures),[])

    def test_partial_crawl_restarts_configured_seeds_after_retryable_errors(self):
        class DenyAllParser:
            def can_fetch(self, agent, url): return False
        class Client:
            async def __aenter__(self): return self
            async def __aexit__(self, *args): return None

        urls=[]
        async def fake_load_robots(url, client, cache):
            urls.append(url)
            return DenyAllParser(), []

        seeds=["https://www.pccoepune.com/seed-a","https://www.pccoepune.com/seed-b"]
        retry=["https://www.pccoepune.com/previous-timeout"]
        with tempfile.TemporaryDirectory() as directory, \
             patch("app.crawler.running",False), \
             patch("app.crawler.last_sync",{"status":"partial","errors":[{"url":retry[0],"error":"ReadTimeout"}]}), \
             patch("app.crawler._read_json",return_value=None), \
             patch("app.crawler._write_json"), \
             patch("app.crawler._checkpoint_path",Path(directory)/"checkpoint.json"), \
             patch("app.crawler._status_path",Path(directory)/"status.json"), \
             patch("app.crawler._seed_urls",return_value=seeds), \
             patch("app.crawler._retryable_urls",return_value=retry), \
             patch("app.crawler.load_robots",new=AsyncMock(side_effect=fake_load_robots)), \
             patch("app.crawler.add_sitemap",new=AsyncMock()), \
             patch("app.crawler.httpx.AsyncClient",return_value=Client()), \
             patch("app.crawler._url_rejection",return_value=None), \
             patch.object(settings,"max_crawl_pages",100):
            result=asyncio.run(__import__("app.crawler",fromlist=["crawl"]).crawl())

        self.assertEqual(urls[1:],[*retry,*seeds])
        self.assertEqual(result["status"],"complete")

    def test_crawler_follows_only_in_scope_redirects_for_robots_and_sitemaps(self):
        class Response:
            def __init__(self,status,headers=None,body=b""):
                self.status_code=status
                self.headers=headers or {}
                self.is_redirect=status in {301,302,303,307,308}
                self.body=body
            async def __aenter__(self): return self
            async def __aexit__(self,*args): return None
            async def aiter_bytes(self):
                yield self.body
        class Client:
            def __init__(self,responses): self.responses=iter(responses); self.urls=[]
            def stream(self,method,url):
                self.urls.append(url)
                return next(self.responses)
        robots_body=b"User-agent: *\nDisallow: /private/\nSitemap: https://www.pccoepune.com/sitemap.xml\n"
        client=Client([
            Response(302,{"location":"https://www.pccoepune.com/robots.txt"}),
            Response(200,body=robots_body),
        ])
        cache={}
        with patch("app.crawler.safe_url",return_value=True):
            parser,sitemaps=asyncio.run(load_robots("http://pccoepune.com/",client,cache))
        self.assertEqual(client.urls,[
            "http://pccoepune.com/robots.txt","https://www.pccoepune.com/robots.txt",
        ])
        self.assertFalse(parser.can_fetch("PCCOEStudentAssistant","https://www.pccoepune.com/private/file.pdf"))
        self.assertEqual(sitemaps,["https://www.pccoepune.com/sitemap.xml"])

        out_of_scope=Client([Response(302,{"location":"https://example.org/robots.txt"})])
        with patch("app.crawler.safe_url",side_effect=lambda url:"pccoepune.com" in url):
            with self.assertRaisesRegex(RuntimeError,"out-of-scope redirect"):
                asyncio.run(load_robots("https://pccoepune.com/",out_of_scope,{}))

    def test_crawler_stop_requests_graceful_checkpointed_shutdown(self):
        with patch("app.crawler.running",True), patch("app.crawler._stop_requested",False):
            result=request_stop()
            self.assertEqual(result,{"status":"stopping","running":True})
            self.assertTrue(__import__("app.crawler",fromlist=["_stop_requested"])._stop_requested)
        with patch("app.crawler.running",False):
            self.assertEqual(request_stop(),{"status":"not_running","running":False})

    def test_crawler_skips_static_assets_but_keeps_pages_and_documents(self):
        for url in (
            "https://www.pccoepune.com/images/faculty.jpg",
            "https://www.pccoepune.com/assets/app.js",
            "https://www.pccoepune.com/styles/site.css",
            "https://www.pccoepune.com/icons/site.svg",
            "https://www.pccoepune.com/assets/images/fav/manifest.json",
        ):
            self.assertFalse(_crawlable_url(url),url)
        for url in (
            "https://www.pccoepune.com/faculty-profile",
            "https://www.pccoepune.com/admission.php?program=btech",
            "https://www.pccoepune.com/pdf/mechanical-faculty.pdf",
            "https://www.pccoepune.com/data/faculty.json",
        ):
            self.assertTrue(_crawlable_url(url),url)

    def test_dns_failures_are_rechecked_so_temporary_resolution_errors_recover(self):
        host="temporary-dns-failure.pccoepune.com"
        clock=[100]
        with patch.dict("app.crawler._dns_cache",{},clear=True), patch("app.crawler.socket.getaddrinfo",side_effect=[
            OSError("temporary DNS failure"),
            [(None,None,None,None,("8.8.8.8",0))],
        ]) as resolve, patch("app.crawler.time.monotonic",side_effect=lambda:clock[0]):
            self.assertFalse(_public_host(host))
            self.assertFalse(_public_host(host))
            clock[0]=116
            self.assertTrue(_public_host(host))
            self.assertTrue(_public_host(host))
        self.assertEqual(resolve.call_count,2)

    def test_crawler_requeues_a_seeded_faculty_pdf_missing_from_legacy_index(self):
        url="https://www.pccoepune.com/pdf/nba-records/Faculty-List-2023-to-2026-Mech.pdf"
        seen={url}
        with patch("app.crawler.collection.get",return_value={"ids":[]}):
            retry=_retry_unindexed_faculty_rosters([url],seen)
        queue=_prioritize_unseen_seeds(["https://www.pccoepune.com/old-page"],[url],seen,retry)
        seen.difference_update(retry)
        self.assertEqual(retry,[url])
        self.assertEqual(queue[0],url)
        self.assertNotIn(url,seen)

    def test_scanned_faculty_roster_ocr_uses_small_bounded_page_batches(self):
        writer=PdfWriter()
        for _ in range(5):
            writer.add_blank_page(width=612,height=792)
        data=BytesIO()
        writer.write(data)
        responses=[
            type("Response",(),{"text":"Ada Example | Professor | PhD | Thermal systems | Yes\n"*3})(),
            type("Response",(),{"text":"Sam Example | Associate Professor | PhD | Design | Yes\n"*3})(),
        ]
        url="https://www.pccoepune.com/pdf/nba-records/Faculty-List-2023-to-2026-Mech.pdf"
        with patch.object(settings,"gemini_api_key","test-key"), patch.object(settings,"gemini_model","test-model"), patch("google.genai.Client") as client_factory:
            client=client_factory.return_value
            client.models.generate_content.side_effect=responses
            docs=extract("Faculty-List-2023-to-2026-Mech.pdf",data.getvalue(),url)
        self.assertEqual(client.models.generate_content.call_count,2)
        self.assertIn("Pages 1-4",docs[0][0])
        self.assertIn("Pages 5-5",docs[0][0])
        self.assertIn("Sam Example",docs[0][0])
        self.assertEqual(docs[0][1]["extraction"],"gemini-ocr")
        indexed={"ids":["ocr-roster"],"documents":[docs[0][0]],"metadatas":[docs[0][1]]}
        with patch("app.main.collection.get",return_value=indexed):
            roster=_format_faculty_answer(
                "List of teachers of Mechanical department",
                [{"text":docs[0][0],"metadata":docs[0][1],"rank_score":1.0}],
            )
        self.assertIn("Ada Example",roster[0])
        self.assertIn("Sam Example",roster[0])
        self.assertEqual(client_factory.call_count,2)
        self.assertEqual(client_factory.call_args_list,[
            call(
                api_key="test-key",
                http_options={"timeout":60_000,"retry_options":{"attempts":1}},
            ),
            call(
                api_key="test-key",
                http_options={"timeout":60_000,"retry_options":{"attempts":1}},
            ),
        ])
        self.assertEqual(client.close.call_count,2)

    def test_scanned_faculty_roster_ocr_failure_is_reported_without_partial_indexing(self):
        writer=PdfWriter()
        for _ in range(5):
            writer.add_blank_page(width=612,height=792)
        data=BytesIO()
        writer.write(data)
        url="https://www.pccoepune.com/pdf/nba-records/Faculty-List-2023-to-2026-Mech.pdf"
        with patch.object(settings,"gemini_api_key","test-key"), patch.object(settings,"groq_api_key",""), patch("google.genai.Client") as client_factory:
            client=client_factory.return_value
            client.models.generate_content.side_effect=[
                type("Response",(),{"text":"A valid OCR batch with enough readable text."})(),
                TimeoutError("timed out"),
            ]
            with self.assertRaisesRegex(RuntimeError,"pages 5-5: TimeoutError"):
                extract("Faculty-List-2023-to-2026-Mech.pdf",data.getvalue(),url)
        self.assertEqual(client.close.call_count,2)

    def test_scanned_roster_falls_back_to_configured_vision_model_when_gemini_is_unavailable(self):
        writer=PdfWriter()
        for _ in range(5):
            writer.add_blank_page(width=612,height=792)
        data=BytesIO()
        writer.write(data)
        url="https://www.pccoepune.com/pdf/nba-records/Faculty-List-2023-to-2026-Mech.pdf"
        ocr_rows="Ada Example | Professor | PhD | Thermal systems | Yes\n"
        with patch.object(settings,"gemini_api_key","test-gemini-key"), patch.object(settings,"groq_api_key","test-groq-key"), patch.object(settings,"groq_ocr_model","unit-test-vision"), patch("google.genai.Client") as gemini_factory, patch("app.ingest._groq_ocr_pages",return_value=ocr_rows) as groq_ocr:
            gemini=gemini_factory.return_value
            gemini.models.generate_content.side_effect=RuntimeError("provider unavailable")
            docs=extract("Faculty-List-2023-to-2026-Mech.pdf",data.getvalue(),url)
        self.assertEqual(groq_ocr.call_count,3)
        self.assertEqual(groq_ocr.call_args_list[0].args[1],[0,1])
        self.assertEqual(groq_ocr.call_args_list[1].args[1],[2,3])
        self.assertEqual(groq_ocr.call_args.args[1],[4])
        self.assertEqual(docs[0][1]["extraction"],"groq-vision-ocr")
        self.assertEqual(docs[0][0].count("Ada Example"),3)
        gemini.close.assert_called_once()

    def test_groq_vision_retries_rate_limit_using_provider_cooldown(self):
        import httpx
        from groq import RateLimitError
        from app.ingest import _groq_completion_with_retry

        request=httpx.Request("POST","https://api.groq.com/openai/v1/chat/completions")
        response=httpx.Response(429,headers={"retry-after":"3"},request=request)
        error=RateLimitError("rate limited",response=response,body=None)
        expected=object()
        create=Mock(side_effect=[error,expected])
        with patch("app.ingest.time.sleep") as sleep:
            result=_groq_completion_with_retry(create,model="vision-test")
        self.assertIs(result,expected)
        self.assertEqual(create.call_count,2)
        sleep.assert_called_once_with(3.0)

    def test_multilingual_detector_handles_multiple_writing_systems(self):
        self.assertTrue(_looks_multilingual("कंप्यूटर विभाग के क्लब कौन से हैं"))
        self.assertTrue(_looks_multilingual("ما هي أندية قسم الحاسوب؟"))
        self.assertTrue(_looks_multilingual("¿Cuáles son los clubes de informática?"))

    def test_configured_llm_localizes_without_becoming_an_evidence_source(self):
        class FakeResponse:
            def raise_for_status(self): pass
            def json(self): return {"choices":[{"message":{"content":"إجابة مترجمة [1]"}}]}
        with patch.object(settings,"llm_provider","groq"), patch.object(settings,"groq_api_key","unit-test-key"), patch("httpx.post",return_value=FakeResponse()) as request:
            answer=_translate_grounded_answer("ما هي أندية قسم الحاسوب؟","Computer clubs are ACM and OWASP [1].")
        self.assertEqual(answer,"إجابة مترجمة [1]")
        prompt=request.call_args.kwargs["json"]["messages"][0]["content"]
        self.assertIn("Do not add, remove, correct, or infer facts",prompt)

    def test_english_clarification_is_not_rewritten_by_translation_model(self):
        clarification="Which program (B.Tech, M.Tech, or MCA) and year/semester should I use?"
        with patch.object(settings,"llm_provider","gemini"), patch.object(settings,"gemini_api_key","unit-test-key"), patch("httpx.post") as request:
            translated=_translate_grounded_answer("give me syllabus of computer department",clarification)
        self.assertEqual(translated,clarification)
        request.assert_not_called()

    def test_club_answer_uses_department_chapter_and_activity_pages(self):
        pages={
            "https://computer.pccoepune.com/sdw-chapters":("Professional Student Chapters | PCCOE Computer Engineering","Joining professional student chapters such as ACM, ACM-W, OWASP, GDGC, and LFDT provides our students with professional networks.\nLink: Visit Website | https://iiris.vercel.app/"),
            "https://computer.pccoepune.com/sdw-coordinators-desk":("Student Development & Welfare Coordinator Desk | PCCOE Computer Engineering","Developer Clubs Coordinator (Coding Club, GDSC, Open-Source Club, Software Development Club)\nSecurity & Trust Club Coordinator (OWASP, LFDT, Trust Lab IIT Bombay)\nIoT, Intelligence & Robotics Innovation Society coordinator\nStudent Association (CESA), Chapters, Clubs and coordination of all co-curricular activities"),
            "https://computer.pccoepune.com/sdw-student-activities":("Student Activities | PCCOE Computer Engineering","Table: S.N. | Organization / Chapter | Event Name\n1 | Codechef Student Chapter | Hackathon\n2 | PCCoE IEEE Student Branch | Event"),
        }
        def fake_get(where=None,include=None,**kwargs):
            url=(where or {}).get("url")
            if url not in pages: return {"ids":[],"documents":[],"metadatas":[]}
            title,text=pages[url]
            return {"ids":["fixture"],"documents":[text],"metadatas":[{"title":title,"url":url,"type":"HTML","category":"Student activities and events","department":"Computer Engineering"}]}
        evidence=[{"text":text,"metadata":{"title":title,"url":url,"type":"HTML","category":"Student activities and events","department":"Computer Engineering"},"rank_score":0.9}
                  for url,(title,text) in pages.items()]
        with patch("app.main.collection.get",side_effect=fake_get):
            result=_format_clubs_answer("List clubs in Computer department",evidence)
        self.assertIsNotNone(result)
        self.assertIn("ACM-W",result[0])
        self.assertIn("Coding Club",result[0])
        self.assertIn("Security & Trust Club",result[0])
        self.assertIn("Codechef Student Chapter",result[0])
        self.assertNotIn("and LFDT",result[0])
        self.assertEqual(len(source_references(result[1],max_sources=3)),3)

    def test_department_club_query_can_be_answered_from_collegewide_source_with_scope(self):
        source={
            "text":"College-wide clubs: Robotics Club, Astronomy Club",
            "metadata":{
                "title":"PCCOE Student Activities","url":"https://www.pccoepune.com/student-activities",
                "source_key":"https://www.pccoepune.com/student-activities","source_id":"global-activities",
                "chunk":0,"type":"HTML","category":"Student activities and events",
                "department":"Institution-wide",
            },
            "rank_score":0.9,"score":0.9,"coverage":0.8,"line_coverage":0.8,
        }
        question="List Computer Engineering student clubs"
        with patch("app.main._refresh_retrieved_sources"), \
             patch("app.main.knowledge_agent.retrieve",return_value=[source]), \
             patch("app.main._live_web_answer",return_value=None):
            result=answer(question)
        self.assertIn("College-wide PCCOE organizations",result["answer"])
        self.assertIn("not a department-only list",result["answer"])
        self.assertIn("Robotics Club",result["answer"])
        self.assertEqual(result["sources"][0]["url"],source["metadata"]["url"])
        self.assertIn("[1]",result["answer"])

    def test_irrelevant_department_page_does_not_count_as_club_evidence(self):
        question="List Computer Engineering student clubs"
        faculty={
            "text":"Computer Engineering faculty profiles, teaching staff, and professor contact details.",
            "metadata":{
                "title":"Computer Engineering Faculty","url":"https://computer.pccoepune.com/faculty-profile",
                "category":"Faculty and official contacts","department":"Computer Engineering",
            },
            "rank_score":0.99,"score":0.99,"coverage":0.9,"line_coverage":0.9,
        }
        with patch("app.main._refresh_retrieved_sources"), \
             patch("app.main.knowledge_agent.retrieve",return_value=[faculty]), \
             patch("app.main._live_web_answer",return_value=None), \
             patch("app.main.generate") as generate:
            result=answer(question)
        self.assertEqual(result["sources"],[])
        self.assertIn("couldn’t find an indexed official PCCOE passage",result["answer"])
        self.assertNotIn("source material you provided",result["answer"].lower())
        generate.assert_not_called()

    def test_generic_fee_query_searches_before_asking_for_a_category(self):
        self.assertEqual(detect_fee_subtopic("hostel fees"),"hostel")
        self.assertEqual(detect_fee_subtopic("mess charges"),"mess")
        self.assertEqual(detect_fee_subtopic("tuition fee for engineering"),"tuition")
        self.assertEqual(detect_fee_subtopic("fees"),"generic_fee")
        self.assertIsNone(clarify_if_underspecified("fees"))
        broad_question="what is fees of pccoe"
        self.assertTrue(is_fee_category_breakdown_query(broad_question))
        self.assertIn("complete_list",analyze_query(broad_question)["requested_information"])
        self.assertTrue(wants_comprehensive_answer(broad_question))
        question="tell me category wise fees for pccoe"
        self.assertTrue(is_fee_category_breakdown_query(question))
        self.assertIn("complete_list",analyze_query(question)["requested_information"])
        self.assertTrue(wants_comprehensive_answer(question))

    def test_generic_fee_overview_does_not_get_blocked_by_program_clarification(self):
        with patch.object(settings,"llm_provider","groq"), \
             patch.object(settings,"groq_api_key","unit-test-key"), \
             patch.object(settings,"gemini_api_key",""), \
             patch("app.main._model_query_plan",return_value=((),"Which program do you mean?",True)), \
             patch("app.main.knowledge_agent.retrieve",return_value=[]), \
             patch("app.main.collection.get",return_value={}), \
             patch("app.main._live_web_answer",return_value=None) as live:
            result=answer("what is fees of pccoe")
        self.assertEqual(result["generation"],"insufficient-category-fee-evidence")
        self.assertNotEqual(result["generation"],"clarification")
        live.assert_called_once()

    def test_category_wise_fee_answer_keeps_programs_and_routes_separate(self):
        schedules=[
            (
                "https://www.pccoepune.com/pdf/fee-structure-2026-27/First-Year-ENGG-CAP-AY-2026-27.pdf",
                "First-year B.Tech CAP",
                "Sr.No | Fees Head | OPEN | SC/ST | DT-VJ/NTB/SCBC with Valid NCL (Annual Income below 8.0 Lakh) | OBC/EWS/EBC/SEBC with Valid Certificates (Annual Income below 8.0 Lakh) | TFWS | JK-Migrant/N UET | PMSSS | GIRLS (Annual Income below 8.0 Lakh) | OPEN (OMS) (Outside Maharashtra State Student)\nTotal Fees Payable at the Time of Admission | 194746 | 1746 | 26913 | 110830 | 26913 | 26246 | 2246 | 26913 | 195246",
            ),
            (
                "https://www.pccoepune.com/pdf/fee-structure-2026-27/Direct-Second-Year-ENGG-CAP-AY-2026-27.pdf",
                "Direct Second Year Engineering CAP",
                "Total Fees PayableattheTime\nofAdmission\n177499\n1499\n24455\n100977\n24455\n177999",
            ),
            (
                "https://www.pccoepune.com/pdf/fee-structure-2026-27/FY-Engineering-Fees-Structure-(A-CAP)-AY-2026-27.pdf",
                "First-year B.Tech A-CAP",
                "Total Fees Payable at the 194746 195246 1746\nTime of Admission (Rs.)",
            ),
            (
                "https://www.pccoepune.com/pdf/fee-structure-2026-27/First-Year-MCA-CAP-AY-2026-27.pdf",
                "First-year MCA CAP",
                "Sr.No | Fees Head | OPEN | SC/ST | DT-VI/NT/SBC/SEBC with Valid NCL (Annual Income below 8.0 Lakh) | OBC/EWS/EBC/SEBC with Valid Certificates (Annual Income below 8.0 Lakh) | TFWS | GIRLS EBC/EWS/SEBC (Annual Income below 8.0 Lakh) | OPEN (OMS) (Outside Maharashtra State Student)\nTotal Fees Payable at the Time of Admission | 125779 | 1279 | 71649 | 17518 | 17518 | 17518 | 126779",
            ),
        ]
        documents=[]
        metadatas=[]
        for url,title,text in schedules:
            documents.append(text)
            metadatas.append({
                "title":title,
                "url":url,
                "source_key":url,
                "category":"Tuition and fees",
                "type":"PDF",
                "page":1,
                "chunk":0,
            })
        stored={"documents":documents,"metadatas":metadatas}
        with patch("app.main.collection.get",return_value=stored):
            formatted=_format_category_wise_fee_answer("tell me category wise fees for pccoe")
            mca_only=_format_category_wise_fee_answer("MCA category wise fees for pccoe")
        self.assertIsNotNone(formatted)
        self.assertIn("First-year B.Tech — CAP",formatted[0])
        self.assertIn("DT-VJ/NT/SBC with valid NCL (annual income below Rs. 8 lakh) | ₹24,455",formatted[0])
        self.assertIn("OBC/EWS/EBC/SEBC with valid certificates (annual income below Rs. 8 lakh) | ₹100,977",formatted[0])
        self.assertIn("First-year B.Tech — A-CAP",formatted[0])
        self.assertIn("MCA — CAP",formatted[0])
        self.assertIsNotNone(mca_only)
        self.assertIn("MCA — CAP",mca_only[0])
        self.assertNotIn("B.Tech",mca_only[0])

        with patch("app.main.collection.get",return_value=stored), \
             patch("app.main.knowledge_agent.retrieve",return_value=[]), \
             patch("app.main._refresh_retrieved_sources"):
            result=answer("tell me category wise fees for pccoe")
        self.assertIn("PCCOE category-wise fees (2026-27)",result["answer"])
        self.assertIn("First-year B.Tech — CAP",result["answer"])
        self.assertIn("MCA — CAP",result["answer"])
        self.assertNotIn("Here is the relevant information I could extract",result["answer"])
        self.assertEqual(len(result["sources"]),4)

        old_promo={
            "text":"B.Voc Programs Pune — Skill-Based Degrees | Check eligibility, fees & apply now! Academic year 2021-2022",
            "metadata":{
                "title":"B.Voc Programs Pune - Skill-Based Degrees | PCCOE",
                "url":"https://www.pccoepune.com/bvoc-programs.php",
                "category":"Tuition and fees",
                "department":"Institution-wide",
            },
            "rank_score":0.99,
            "score":0.99,
        }
        with patch("app.main.collection.get",return_value=stored), \
             patch("app.main.knowledge_agent.retrieve",return_value=[old_promo]), \
             patch("app.main._refresh_retrieved_sources"):
            broad_result=answer("what is fees of pccoe")
        self.assertIn("PCCOE category-wise fees (2026-27)",broad_result["answer"])
        self.assertIn("First-year B.Tech — CAP",broad_result["answer"])
        self.assertIn("MCA — CAP",broad_result["answer"])
        self.assertNotIn("B.Voc Programs Pune",broad_result["answer"])
        self.assertNotIn("2021-2022",broad_result["answer"])
        self.assertFalse(broad_result["fallback"])

    def test_live_only_fee_question_uses_fresh_sources_without_index_retrieval(self):
        expected={
            "answer":"Live fee overview",
            "sources":[{"title":"Official fee schedule","url":"https://www.pccoepune.com/fee-structure.php"}],
            "fallback":False,
        }
        with patch.object(settings,"source_storage_mode","memory"), \
             patch("app.main._live_web_answer",return_value=expected) as live, \
             patch("app.main.knowledge_agent.retrieve") as retrieve:
            result=answer("what is fees of pccoe")
        self.assertEqual(result,expected)
        live.assert_called_once()
        retrieve.assert_not_called()

    def test_missing_department_does_not_prevent_broad_official_search(self):
        self.assertIsNone(clarify_if_underspecified("Who is the HOD?"))
        self.assertIsNone(clarify_if_underspecified("show placements"))
        self.assertIsNone(clarify_if_underspecified("PCCOE clubs"))

    def test_conversations_survive_store_recreation(self):
        data_dir=Path(__file__).resolve().parents[1]/"data"
        data_dir.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=data_dir) as directory:
            store=ConversationStore(directory)
            session=store.create()
            store.append_turn(session,"Who is the Mechanical HOD?",{"answer":"Dr. Example","sources":[{"title":"Roster","url":"https://example.org"}],"fallback":False,"generation":"model"})
            reopened=ConversationStore(directory)
            self.assertEqual(reopened.history(session),[
                {"role":"user","content":"Who is the Mechanical HOD?"},
                {"role":"assistant","content":"Dr. Example","sources":[{"title":"Roster","url":"https://example.org"}]},
            ])
            self.assertEqual(reopened.messages(session)[-1]["sources"][0]["title"],"Roster")
            self.assertEqual(reopened.messages(session)[-1]["generation"],"model")

    def test_conversation_store_migrates_existing_messages_table(self):
        with tempfile.TemporaryDirectory() as directory:
            database=Path(directory)/"conversations.sqlite3"
            with sqlite3.connect(database) as db:
                db.execute("CREATE TABLE conversations (session_id TEXT PRIMARY KEY, created_at TEXT DEFAULT CURRENT_TIMESTAMP)")
                db.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, sources TEXT NOT NULL DEFAULT '[]', fallback INTEGER NOT NULL DEFAULT 0, created_at TEXT DEFAULT CURRENT_TIMESTAMP)")
            db.close()
            store=ConversationStore(directory)
            session=store.create()
            store.append_turn(session,"A general question",{"answer":"A general answer","sources":[],"fallback":False,"generation":"general-model"})
            self.assertEqual(store.messages(session)[-1]["generation"],"general-model")

    def test_conversation_context_keeps_last_sixty_question_answer_pairs(self):
        data_dir=Path(__file__).resolve().parents[1]/"data"
        data_dir.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=data_dir) as directory:
            store=ConversationStore(directory)
            session=store.create()
            for index in range(65):
                store.append_turn(session,f"Question {index}",{"answer":f"Answer {index}","sources":[],"fallback":False})
            history=store.history(session)
        self.assertEqual(len(history),120)
        self.assertEqual(history[0]["content"],"Question 5")
        self.assertEqual(history[-1]["content"],"Answer 64")

    def test_conversation_context_includes_older_turns_and_cited_page_links(self):
        history=[
            {"role":"user","content":f"Question {index}"}
            for index in range(30)
        ]
        history.extend([
            {
                "role":"assistant",
                "content":"Rahul is listed as an Assistant Professor.",
                "sources":[{"title":"Faculty profile","url":"https://computer.pccoepune.com/faculty-profile"}],
            }
        ])
        context=_conversation_context(history)
        self.assertIn("Question 0",context)
        self.assertIn("Question 29",context)
        self.assertIn("Faculty profile",context)
        self.assertIn("https://computer.pccoepune.com/faculty-profile",context)

    def test_short_followup_inherits_the_previous_topic(self):
        history=[
            {"role":"user","content":"What are Computer Engineering placements?"},
            {"role":"assistant","content":"The department reports recent placement results."},
        ]
        with patch("app.main.knowledge_agent.retrieve",return_value=[]) as retrieve, \
             patch("app.main._live_web_answer",return_value=None):
            answer("Tell me more",history)
        self.assertIn(
            "What are Computer Engineering placements?\nFollow-up: Tell me more",
            retrieve.call_args.args[0],
        )

    def test_pronoun_followup_reuses_person_and_cited_profile_link(self):
        profile={"title":"Computer Engineering Faculty Profile","url":"https://computer.pccoepune.com/faculty-profile"}
        history=[
            {"role":"user","content":"Who is Rahul Pitale?"},
            {"role":"assistant","content":"Rahul is listed as an Assistant Professor.","sources":[profile]},
        ]
        with patch("app.main.knowledge_agent.retrieve",return_value=[]) as retrieve, \
             patch("app.main.search",return_value=[]), \
             patch("app.main._live_web_answer",return_value=None):
            answer("his personal page link",history)
        self.assertIn(
            "Who is Rahul Pitale?\nFollow-up: his personal page link",
            retrieve.call_args.args[0],
        )
        self.assertIn(profile["url"],retrieve.call_args.kwargs["conversation_context"])
    def test_chunks_preserve_table_rows_and_stay_bounded(self):
        text="Detailed Syllabus\nUnit I | Distributed Systems | 07 hours\n" + ("A course outcome about distributed systems. " * 80)
        chunks=_chunks(text,size=320,overlap=40)
        self.assertGreater(len(chunks),1)
        self.assertTrue(any("Unit I | Distributed Systems | 07 hours" in chunk for chunk in chunks))
        self.assertTrue(all(len(chunk)<=320 for chunk in chunks))

    def test_html_table_values_keep_the_heading_and_column_labels(self):
        from bs4 import BeautifulSoup
        html="""<main><h2>Student support services</h2><table>
        <caption>Library service hours</caption><tr><th>Service</th><th>Day</th><th>Hours</th></tr>
        <tr><td>Reading room</td><td>Sunday</td><td>08:00 to 18:00</td></tr></table></main>"""
        text=extract_html(BeautifulSoup(html,"html.parser"),"https://www.pccoepune.com/services.php")
        self.assertIn("Student support services | Library service hours",text)
        self.assertIn("Service: Reading room",text)
        self.assertIn("Day: Sunday",text)
        self.assertIn("Hours: 08:00 to 18:00",text)

    def test_xml_values_keep_their_structural_path_and_attribute_labels(self):
        xml=b"""<services><service id="library"><name>Reading room</name>
        <availability>Sunday 08:00 to 18:00</availability></service></services>"""
        text=_xml_payload_text(xml)
        self.assertIn("services/service/@id: library",text)
        self.assertIn("services/service/name: Reading room",text)
        self.assertIn("services/service/availability: Sunday 08:00 to 18:00",text)

    def test_json_data_with_unanticipated_fields_remains_searchable(self):
        from app.crawler import _json_payload_text
        text=_json_payload_text(
            '{"studentServices":[{"name":"Reading room",'
            '"openingWindow":"Sunday 08:00 to 18:00","bookingRequired":true}],'
            '"annualCharge":0}'
        )
        self.assertIn("name | Reading room",text)
        self.assertIn("openingWindow | Sunday 08:00 to 18:00",text)
        self.assertIn("bookingRequired | True",text)
        self.assertIn("annualCharge: 0",text)

    def test_docx_table_rows_retain_heading_and_label_to_value_associations(self):
        from docx import Document
        from app.ingest import extract
        document=Document()
        document.add_heading("Student support services",level=1)
        table=document.add_table(rows=2,cols=3)
        for cell,value in zip(table.rows[0].cells,("Service","Day","Hours")):
            cell.text=value
        for cell,value in zip(table.rows[1].cells,("Reading room","Sunday","08:00 to 18:00")):
            cell.text=value
        payload=BytesIO()
        document.save(payload)
        extracted=extract("services.docx",payload.getvalue(),"https://www.pccoepune.com/services.docx")
        text=extracted[0][0]
        self.assertIn("Student support services | Columns: Service | Day | Hours",text)
        self.assertIn("Service: Reading room",text)
        self.assertIn("Hours: 08:00 to 18:00",text)

    def test_xlsx_and_csv_rows_retain_headers_and_zero_amounts(self):
        from openpyxl import Workbook
        from app.ingest import extract
        workbook=Workbook()
        sheet=workbook.active
        sheet.title="Service charges"
        sheet.append(["Service","Academic year","Amount"])
        sheet.append(["Application processing","2034-2035",0])
        payload=BytesIO()
        workbook.save(payload)
        xlsx=extract("charges.xlsx",payload.getvalue(),"https://www.pccoepune.com/charges.xlsx")[0][0]
        csv=extract("charges.csv",b"Service,Academic year,Amount\nApplication processing,2034-2035,0\n")[0][0]
        for text in (xlsx,csv):
            self.assertIn("Service: Application processing",text)
            self.assertIn("Academic year: 2034-2035",text)
            self.assertIn("Amount: 0",text)

    def test_pptx_table_rows_retain_slide_and_column_context(self):
        from pptx import Presentation
        from pptx.util import Inches
        from app.ingest import extract
        presentation=Presentation()
        slide=presentation.slides.add_slide(presentation.slide_layouts[5])
        slide.shapes.title.text="Student support services"
        table=slide.shapes.add_table(2,2,Inches(1),Inches(1),Inches(6),Inches(1)).table
        for cell,value in zip(table.rows[0].cells,("Service","Availability")):
            cell.text=value
        for cell,value in zip(table.rows[1].cells,("Counselling centre","By appointment")):
            cell.text=value
        payload=BytesIO()
        presentation.save(payload)
        text=extract("services.pptx",payload.getvalue(),"https://www.pccoepune.com/services.pptx")[0][0]
        self.assertIn("Student support services",text)
        self.assertIn("Service: Counselling centre",text)
        self.assertIn("Availability: By appointment",text)

    def test_pdf_pages_are_independently_indexed_with_citable_page_numbers(self):
        from app.ingest import extract
        class FakePage:
            def __init__(self,text): self.text=text
            def extract_text(self,**kwargs): return self.text
        class FakeReader:
            def __init__(self,_): self.pages=[
                FakePage("Student support services page one. Library hours are Monday through Friday from 08:00 until 18:00. Contact the circulation desk for access."),
                FakePage("Student support services page two. The reading room is open on Sunday from 08:00 until 18:00. Students must show their college identity card."),
            ]
        url="https://www.pccoepune.com/student-services.pdf"
        with patch("app.ingest.PdfReader",FakeReader):
            docs=extract("student-services.pdf",b"synthetic pdf",url)
        self.assertEqual([meta["page"] for _,meta in docs],[1,2])
        self.assertEqual([meta["source_id"] for _,meta in docs],[url+"::page:1",url+"::page:2"])
        sources=source_references([
            {"text":text,"metadata":meta,"rank_score":0.9-index*0.1}
            for index,(text,meta) in enumerate(docs)
        ])
        self.assertEqual([source["url"] for source in sources],[
            url+"#page=1",url+"#page=2",
        ])

    def test_comprehensive_extractive_answer_includes_details_across_chunks_with_citations(self):
        question="Give me a complete overview of student support services"
        self.assertTrue(wants_comprehensive_answer(question))
        hits=[]
        for index,detail in enumerate((
            "The library opens at 08:00 on weekdays.",
            "The reading room remains open on Sunday.",
            "Students can borrow four books at one time.",
            "The help desk assists with online resources.",
            "The accessibility office provides assistive technology.",
            "The counselling centre accepts confidential appointments.",
            "The clinic is open during regular college hours.",
            "The bus office publishes route updates each month.",
            "The sports office lends equipment to registered students.",
            "The student section verifies identity documents.",
        )):
            url=f"https://www.pccoepune.com/support-{index}.php"
            hits.append({
                "text":f"Student support services: {detail}",
                "metadata":{"title":"Student support services","url":url,"category":"Student services"},
                "rank_score":0.9-index*0.01,
            })
        answer_text=generate_extractively(question,hits)
        for hit in hits:
            detail=hit["text"].split(": ",1)[1]
            self.assertIn(detail,answer_text)
        self.assertEqual(len(re.findall(r"\[\d+\]",answer_text)),2*len(hits))
        self.assertIn("Official sources:",answer_text)

    def test_comprehensive_source_expansion_gathers_multiple_relevant_official_pages(self):
        question="Give me a complete overview of student support services"
        hits=[]
        page_documents={}
        for index in range(6):
            source=f"https://www.pccoepune.com/support-{index}.php"
            body=f"Student support services: service {index} provides verified assistance to students."
            meta={"title":"Student support services","url":source,"source_key":source,"source_id":source,
                  "chunk":0,"department":"Institution-wide","category":"Student services"}
            hits.append({"text":body,"metadata":meta,"score":0.9-index*0.01,
                         "rank_score":0.9-index*0.01,"line_coverage":0.9})
            page_documents[source]=([body],[meta])
        def get_source(where,**kwargs):
            return dict(zip(("documents","metadatas"),page_documents[where["source_key"]]))
        with patch("app.agent.collection.get",side_effect=get_source):
            expanded=PCCOEKnowledgeAgent()._expand_relevant_sources(question,hits)
        self.assertEqual(len({hit["metadata"]["url"] for hit in expanded}),6)
        self.assertTrue(all("student support services" in hit["text"].lower() for hit in expanded))

    def test_comprehensive_answer_passes_multiple_pages_to_grounded_composition(self):
        question="Give me a complete overview of student support services"
        hits=[]
        for index in range(6):
            url=f"https://www.pccoepune.com/support-{index}.php"
            hits.append({
                "text":f"Student support services include verified service detail {index} for students.",
                "metadata":{"title":"Student support services","url":url,"category":"Student services"},
                "score":0.9-index*0.01,"rank_score":0.9-index*0.01,"coverage":0.9,
            })
        with patch("app.main.clarify_if_underspecified",return_value=None), \
             patch("app.main.knowledge_agent.retrieve",return_value=hits), \
             patch("app.main._refresh_retrieved_sources"), \
             patch("app.main._compose_grounded_answer",return_value=("Grounded overview.",[], "fallback")) as compose:
            response=answer(question)
        self.assertEqual(response["answer"],"Grounded overview.")
        evidence=compose.call_args.args[1]
        self.assertEqual(len(evidence),6)
        self.assertEqual(compose.call_args.kwargs["max_sources"],8)
        self.assertEqual({hit["metadata"]["url"] for hit in evidence},{hit["metadata"]["url"] for hit in hits})

    def test_query_terms_keep_abbreviations_and_normalize_variants(self):
        self.assertIn("ai",_terms("AI syllabus"))
        self.assertIn("it",_terms("IT syllabus"))
        self.assertIn("final",_terms("fourth year"))
        self.assertIn("system",_terms("Distributed Systems"))

    def test_syllabus_pdf_table_rows_join_wrapped_course_names(self):
        text="""Semester V
BCE25PC01 Theory of 2 - 1 3 2 - 1 1 20 20 60 - - - 100
Computation
BCE25PE01 Program Elective 4 - 4 2 4 - 1 10 10 30 50 - 50 150
-03 Course I"""
        rows=_syllabus_course_rows(text)
        self.assertIn(("BCE25PC01","Theory of Computation"),rows)
        self.assertIn(("BCE25PE01-03","Program Elective Course I"),rows)

    def test_syllabus_formatter_prefers_requested_btech_ai_ml_course_over_mtech(self):
        question="give me syllabus of machine learning from computer science and engineering(AI and ML) B.Tech"
        btech_url="https://aiml.pccoepune.com/assets/docs/Syllabus/SY-B.Tech-CSE-(AI-ML).pdf"
        mtech_url="https://computer.pccoepune.com/assets/pdf/M.Tech-Computer-Engg-syllabus-2022-23.pdf"
        btech_text=("Department of Computer Science & Engineering (AI & ML)\n"
                    "Program: B. Tech. CSE (AI & ML) Semester : IV Course : Machine Learning Code : BCS4409\n"
                    "Detailed Syllabus\nUnit I: Introduction to Machine Learning\nSupervised learning, regression, classification.\n"
                    "Unit II: Regression Analysis\nLinear regression, logistic regression.")
        continuation_text=("Unsupervised learning:\nIV Introduction to clustering, hierarchical and k-means clustering.\n"
                           "V Introduction to ANN, perceptron, multilayer perceptron and backpropagation.\n"
                           "VI Reinforcement Learning & Ensemble Method: bagging, boosting and stacking.\nTotal 45")
        mtech_text=("Program: M.Tech Computer Engineering Semester: II Course: Machine Learning Code: MCE2407\n"
                    "Unit I: Introduction to Advanced Machine Learning")
        btech_meta={"title":"SY-B.Tech-CSE-(AI-ML).pdf","url":btech_url,"source_key":btech_url,"source_id":btech_url+"::page:38","category":"Syllabus and curriculum","type":"PDF","department":"Artificial Intelligence and Machine Learning","page":38,"academic_year":"2024-2025","chunk":0}
        continuation_meta={**btech_meta,"page":39,"source_id":btech_url+"::page:39","chunk":0}
        mtech_meta={"title":"M.Tech-Computer-Engg-syllabus-2022-23.pdf","url":mtech_url,"source_key":mtech_url,"category":"Syllabus and curriculum","type":"PDF","department":"Computer Engineering","page":45,"chunk":0}
        hits=[
            {"text":mtech_text,"metadata":mtech_meta,"score":0.95,"rank_score":0.95},
            {"text":btech_text,"metadata":btech_meta,"score":0.65,"rank_score":0.65},
        ]
        with patch("app.main.collection.get",return_value={"documents":[btech_text,continuation_text],"metadatas":[btech_meta,continuation_meta]}):
            result=_format_syllabus_answer(question,hits)
        self.assertIsNotNone(result)
        self.assertIn("BCS4409",result[0])
        self.assertIn("Unit I: Introduction to Machine Learning",result[0])
        self.assertIn("IV Introduction to clustering",result[0])
        self.assertIn("V Introduction to ANN",result[0])
        self.assertIn("VI Reinforcement Learning",result[0])
        self.assertNotIn("MCE2407",result[0])
        self.assertEqual({hit["metadata"]["page"] for hit in result[1]},{38,39})

    def test_syllabus_formatter_reads_third_year_semester_tables(self):
        question="what is syllabus of b tech Electronics and Telecommunication department third year"
        url="https://entc.pccoepune.com/pdf/UG-ETC-TY-2024-25.pdf"
        text=("STRUCTURE FOR THIRD YEAR B. TECH (E&TC ENGINEERING)\n"
              "SEM-V\nB.TECH Semester-V\nCourse Course Course Name Teaching Evaluation Scheme\n"
              "BET5414 PCC Control System 2 - 1 3 3 20 30 50 - - - 100\n")
        meta={"title":"UG-ETC-TY-2024-25.pdf","url":url,"source_key":url,
              "source_id":url+"::page:12","chunk":0,"department":"Electronics and Telecommunication",
              "category":"Syllabus and curriculum","type":"PDF","page":12}
        hit={"text":text,"metadata":meta,"score":0.8,"rank_score":0.8}
        with patch("app.main.collection.get",return_value={"documents":[text],"metadatas":[meta]}):
            result=_format_syllabus_answer(question,[hit])
        self.assertIsNotNone(result)
        self.assertIn("Semester V",result[0])
        self.assertIn("BET5414",result[0])
        self.assertIn("Control System",result[0])

    def test_syllabus_formatter_reads_unicode_semester_and_underscore_marks(self):
        question="what is syllabus of b tech Electronics and Telecommunication department third year"
        url="https://entc.pccoepune.com/pdf/UG-E&TC-TY-2026-27.pdf"
        text=("CURRICULUM STRUCTURE\nThird Year B.Tech. (E&TC Engineering) Semester � V\n"
              "Course Course Course Name L P T Total\nCode Type\n"
              "BET25PC01 PCC Communication 2 _ _ 2 2 _ _ 1 10 10 30 _ _ _ 50\nsystems\n")
        meta={"title":"UG-E&TC-TY-2026-27.pdf","url":url,"source_key":url,
              "source_id":url+"::page:10","chunk":0,"department":"Electronics and Telecommunication",
              "category":"Syllabus and curriculum","type":"PDF","page":10,"academic_year":"2026-2027"}
        hit={"text":text,"metadata":meta,"score":0.8,"rank_score":0.8}
        with patch("app.main.collection.get",return_value={"documents":[text],"metadatas":[meta]}):
            result=_format_syllabus_answer(question,[hit])
        self.assertIsNotNone(result)
        self.assertIn("Semester V",result[0])
        self.assertIn("BET25PC01 - PCC Communication systems",result[0])

    def test_syllabus_formatter_prefers_latest_academic_year_when_unspecified(self):
        question="what is syllabus of b tech Electronics and Telecommunication department third year"
        old_url="https://entc.pccoepune.com/pdf/UG-ETC-TY-2024-25.pdf"
        latest_url="https://entc.pccoepune.com/pdf/UG-E&TC-TY-2026-27.pdf"
        old_text=("Curriculum Structure\nThird Year B.Tech E&TC Engineering Semester-V\n"
                  "Course Code Course Name\nBET24PC01 PCC Old Course\n")
        latest_text=("Curriculum Structure\nThird Year B.Tech E&TC Engineering Semester � V\n"
                     "Course Code Course Name\nBET26PC01 PCC Current Course\n")
        def make_hit(url,title,year,text,page):
            meta={"title":title,"url":url,"source_key":url,"source_id":f"{url}::page:{page}",
                  "chunk":0,"department":"Electronics and Telecommunication",
                  "category":"Syllabus and curriculum","type":"PDF","page":page,
                  "academic_year":year}
            return {"text":text,"metadata":meta,"score":0.8,"rank_score":0.8}
        old_hit=make_hit(old_url,"UG-ETC-TY-2024-25.pdf","2024-2025",old_text,10)
        latest_hit=make_hit(latest_url,"UG-E&TC-TY-2026-27.pdf","2026-2027",latest_text,10)
        documents={old_url:(old_text,old_hit["metadata"]),latest_url:(latest_text,latest_hit["metadata"])}
        def get_source(*,where,include):
            text,meta=documents[where["source_key"]]
            return {"documents":[text],"metadatas":[meta]}
        with patch("app.main.collection.get",side_effect=get_source):
            result=_format_syllabus_answer(question,[old_hit,latest_hit])
        self.assertIsNotNone(result)
        self.assertIn("Current Course",result[0])
        self.assertNotIn("Old Course",result[0])
        self.assertEqual({hit["metadata"]["url"] for hit in result[1]},{latest_url})

    def test_btech_syllabus_correction_returns_requested_degree_and_units(self):
        question="give me syllabus of machine learning from computer science and engineering(AI and ML)"
        btech_url="https://aiml.pccoepune.com/assets/docs/Syllabus/SY-B.Tech-CSE-(AI-ML).pdf"
        mtech_url="https://computer.pccoepune.com/assets/pdf/M.Tech-Computer-Engg-syllabus-2022-23.pdf"
        btech_text=("Department of Computer Science & Engineering (AI & ML)\n"
                    "Program: B. Tech. CSE (AI & ML) Semester : IV Course : Machine Learning Code : BCS4409\n"
                    "Detailed Syllabus:\nUnit I: Basics of machine learning\nSupervised, unsupervised and reinforcement learning.\n"
                    "Unit II: Regression techniques\nLinear, ridge and lasso regression.")
        mtech_text="Program: M.Tech Computer Engineering Course: Machine Learning Code: MCE2407"
        btech_meta={"title":"SY-B.Tech-CSE-(AI-ML).pdf","url":btech_url,"source_key":btech_url,"category":"Syllabus and curriculum","type":"PDF","department":"Artificial Intelligence and Machine Learning","page":38,"chunk":0}
        mtech_meta={"title":"M.Tech-Computer-Engg-syllabus-2022-23.pdf","url":mtech_url,"source_key":mtech_url,"category":"Syllabus and curriculum","type":"PDF","department":"Computer Engineering","page":45,"chunk":0}
        history=[
            {"role":"user","content":question},
            {"role":"assistant","content":"M.Tech Computer Engineering Machine Learning syllabus"},
        ]
        with patch("app.main.knowledge_agent.retrieve",return_value=[
            {"text":mtech_text,"metadata":mtech_meta,"score":0.95,"rank_score":0.95,"coverage":0.9},
            {"text":btech_text,"metadata":btech_meta,"score":0.65,"rank_score":0.65,"coverage":0.7},
        ]), patch("app.main.collection.get",return_value={"documents":[btech_text],"metadatas":[btech_meta]}), patch("app.main._refresh_retrieved_sources"):
            result=answer("not m tech i want for b tech",history)
        self.assertIn("BCS4409",result["answer"])
        self.assertIn("Unit I: Basics of machine learning",result["answer"])
        self.assertNotIn("MCE2407",result["answer"])
        self.assertEqual(result["sources"][0]["url"],btech_url+"#page=38")
        self.assertEqual(syllabus_course_terms(question),{"machine","learning"})

    def test_taxonomy_and_department_metadata(self):
        self.assertEqual(classify_category("https://computer.pccoepune.com/syllabus","Computer Syllabus"),"Syllabus and curriculum")
        self.assertEqual(classify_category("https://www.computer.pccoepune.com/syllabus","Computer Engineering Syllabus","Admissions portal navigation"),"Syllabus and curriculum")
        self.assertEqual(infer_department("https://www.computer.pccoepune.com/syllabus"),"Computer Engineering")
        self.assertEqual(extract_academic_year("Syllabus 2025-26"),"2025-2026")
        self.assertIsNone(extract_academic_year("PCCOE Placement Stats 2025 - 61 LPA"))

    def test_question_bank_has_26_categories_and_language_variants(self):
        path=Path(__file__).resolve().parents[1]/"data"/"question_bank.json"
        questions=json.loads(path.read_text(encoding="utf-8"))["questions"]
        self.assertEqual(len(questions),26)
        self.assertTrue(all({"hi","mr","hinglish"}.issubset(question["variants"]) for question in questions))
        self.assertTrue(all(question["test_status"]=="not_run" for question in questions))

    def test_hod_does_not_join_general_college_contacts_to_a_person(self):
        url="https://www.pccoepune.com/heads-and-deans.php"
        roster={"text":"Head of the Department / Program Heads\nMechanical Engineering | Dr. P.R. Kale | Professor Mechanical\nEmail: pccoeadmin@gmail.com\nPhone: 8087174347",
                "metadata":{"title":"PCCOE Heads and Deans","url":url,"source_key":url,"department":"Institution-wide","type":"HTML"},
                "score":0.9,"rank_score":0.9}
        with patch("app.main.search",return_value=[]):
            result=_format_hod_contact_answer("Who is HOD of Mechanical Engineering? Give email and phone",[roster])
        self.assertIsNotNone(result)
        answer,used=result
        self.assertIn("Dr. P. R. Kale",answer)
        self.assertNotIn("pccoeadmin@gmail.com",answer)
        self.assertNotIn("8087174347",answer)
        self.assertEqual(len(source_references(used,max_sources=2)),1)

    def test_hod_does_not_use_another_departments_roster_entry(self):
        url="https://www.pccoepune.com/heads-and-deans.php"
        computer={"text":"Head of the Department / Program Heads\nComputer Engineering | Dr. Computer Person | Professor Computer","metadata":{"title":"PCCOE Heads and Deans","url":url,"source_key":url,"department":"Institution-wide","type":"HTML"},"score":0.9,"rank_score":0.9}
        with patch("app.main.search",return_value=[]):
            result=_format_hod_contact_answer("Who is the AI ML department HOD?",[computer])
        self.assertIsNone(result)

    def test_hod_query_tolerates_mechanical_department_typo(self):
        url="https://www.pccoepune.com/heads-and-deans.php"
        roster={"text":"Head of the Department / Program Heads\nMechanical Engineering | Dr. P.R. Kale | Professor Mechanical","metadata":{"title":"PCCOE Heads and Deans","url":url,"source_key":url,"department":"Institution-wide","type":"HTML"},"score":0.9,"rank_score":0.9}
        self.assertEqual(resolve_department("Who is HOD of mechnical department?"),("mechanical","Mechanical Engineering"))
        with patch("app.main.search",return_value=[]):
            result=_format_hod_contact_answer("Who is HOD of mechnical department?",[roster])
        self.assertIsNotNone(result)
        self.assertIn("Mechanical Engineering",result[0])
        self.assertIn("Dr. P. R. Kale",result[0])

    def test_hod_parser_ignores_mechanical_dean_rows_before_hod_table(self):
        url="https://www.pccoepune.com/heads-and-deans.php"
        roster={"text":"Associate Dean Administration - I | Dr. N. Vivekanandan | Mechanical\nHead of the Department / Program Heads\nMechanical Engineering | Dr. P.R. Kale | Professor Mechanical","metadata":{"title":"PCCOE Heads and Deans","url":url,"source_key":url,"department":"Institution-wide","type":"HTML"},"score":0.9,"rank_score":0.9}
        with patch("app.main.search",return_value=[]):
            result=_format_hod_contact_answer("Who is HOD of Mechanical department?",[roster])
        self.assertIsNotNone(result)
        self.assertIn("Dr. P. R. Kale",result[0])
        self.assertNotIn("Dr. N. Vivekanandan",result[0])

    def test_regular_answer_evidence_is_limited_to_top_distinct_pages(self):
        hits=[]
        for index in range(7):
            hits.append({"text":f"Evidence {index}","metadata":{"url":f"https://www.pccoepune.com/page-{index}.php","page":None,"type":"HTML"},"rank_score":1-index*0.1})
        hits.append({"text":"duplicate page lower ranked","metadata":{"url":"https://www.pccoepune.com/page-0.php","page":None,"type":"HTML"},"rank_score":0.1})
        compact=_compact_evidence(hits,max_sources=3)
        self.assertEqual(len(compact),3)
        self.assertEqual(len(source_references(compact)),3)
        self.assertEqual(compact[0]["text"],"Evidence 0")

    def test_multi_step_answers_keep_multiple_chunks_from_a_source_page(self):
        hits=[
            {"text":"Page overview","metadata":{"url":"https://www.pccoepune.com/admission.php"},"rank_score":0.9},
            {"text":"Admission step one","metadata":{"url":"https://www.pccoepune.com/admission.php"},"rank_score":0.8},
            {"text":"Admission step two","metadata":{"url":"https://www.pccoepune.com/admission.php"},"rank_score":0.7},
            {"text":"Another official admission source","metadata":{"url":"https://www.pccoepune.com/cap.php"},"rank_score":0.6},
        ]
        compact=_compact_evidence(hits,max_sources=2,max_chunks_per_source=2)
        self.assertEqual([hit["text"] for hit in compact],[
            "Page overview","Admission step one","Another official admission source",
        ])

    def test_admission_process_selection_keeps_step_and_form_instructions(self):
        hits=[
            {"text":"Step 1: Complete seat acceptance through the CET login."},
            {"text":"Login to ERP Pre-Admission Portal and enter Application ID."},
            {"text":"Admission enquiry contact and homepage navigation."},
        ]
        self.assertEqual(_admission_process_chunks(hits),hits[:2])

    def test_extractive_admission_answer_includes_supported_steps(self):
        evidence=[{
            "text":"Page description: PCCOE B.Tech admission process.\nStep 1: Complete seat acceptance (Freeze / Betterment) through your CET login.\nStep 2: Fill out the ERP Admission Form and print it before reporting to the institute.",
            "metadata":{"title":"B.Tech Admissions PCCOE","url":"https://www.pccoepune.com/admission-home.php","category":"Admissions"},
            "rank_score":0.5,
        }]
        result=generate_extractively("What is PCCOE B Tech admission process?",evidence)
        self.assertIn("Step 1: Complete seat acceptance",result)
        self.assertIn("Step 2: Fill out the ERP Admission Form",result)

    def test_comprehensive_extractive_answer_keeps_long_lists_and_skips_marketing_copy(self):
        rows=[
            f"The college offers student services including support option number {number} for students."
            for number in range(1,21)
        ]
        hit={
            "text":"Page description: Explore the services and apply now.\n"+"\n".join(rows),
            "metadata":{"title":"PCCOE Student Services","url":"https://www.pccoepune.com/student-services.php","academic_year":"2025-2061"},
            "rank_score":0.8,
        }
        result=generate_extractively("Which student services does the college offer?",[hit])
        self.assertIn("support option number 1",result)
        self.assertIn("support option number 20",result)
        self.assertNotIn("Page description:",result)
        self.assertNotIn("apply now",result)
        self.assertNotIn("academic year 2025-2061",result)

    def test_department_placement_question_enters_pccoe_retrieval(self):
        self.assertEqual(analyze_query("What were the previous year Computer Engineering placements?")["topic"],"placements")

    def test_recruiter_question_is_a_comprehensive_placement_list(self):
        question="Which companies recruit from PCCOE?"
        plan=analyze_query(question)
        self.assertEqual(plan["topic"],"placements")
        self.assertEqual(plan["requested_information"],["complete_list"])
        self.assertTrue(wants_comprehensive_answer(question))

    def test_recruiter_answer_includes_all_source_sections_and_scopes_off_campus_data(self):
        url="https://www.pccoepune.com/test-placement-list.php"
        def chunk(text,number):
            return {
                "text":text,
                "metadata":{
                    "title":"PCCOE Placement Stats","url":url,"source_key":url,
                    "source_id":url,"chunk":number,"category":"Placements and careers",
                    "department":"Institution-wide","type":"HTML",
                },
                "rank_score":0.9,"score":0.9,"coverage":0.9,"line_coverage":0.9,
            }
        hits=[
            chunk(
                "Campus Placements\n"
                "Few of our IT Product Recruiters : Uber, LinkedIn, Amazon, etc.\n"
                "Few of our Core / Manufacturing Recruiters : Mercedes Benz, Tata Steel, etc.\n"
                "Placement Data",
                0,
            ),
            chunk(
                "PCCOE Top Recruiters (With Higher Salaries):\n"
                "Sr. No. | Company | Salary (Lacs per Year)\n"
                "1 | Uber | 61 L\n2 | LinkedIn | 60.34 L",
                1,
            ),
            chunk(
                "3 | Amazon | 47.88 L\n"
                "Companies with more Job Offers to PCCOE students\n"
                "1 | Capgemini (2024-2025) | 250\n"
                "Major Off Campus Drives conducted by PCET\n"
                "1 | TCS (For all students across Maharashtra) | 4500 | 640\n"
                "2 | IBM (For students across India) | 3500 | 230",
                2,
            ),
        ]
        question="Which companies recruit from PCCOE?"
        result=_format_placement_recruiters_answer(question,hits)
        self.assertIsNotNone(result)
        self.assertIn("IT/product recruiters",result[0])
        self.assertIn("Core/manufacturing recruiters",result[0])
        self.assertIn("Amazon: 47.88 LPA",result[0])
        self.assertIn("Capgemini (2024-2025): 250 offers",result[0])
        self.assertIn("TCS (For all students across Maharashtra): 640 offers from 4500 registered students",result[0])
        self.assertIn("PCET off-campus drives (broader than PCCOE alone)",result[0])
        self.assertEqual(result[0].count("IBM (For students across India)"),1)
        with patch("app.main._refresh_retrieved_sources"), patch("app.main.knowledge_agent.retrieve",return_value=hits):
            response=answer(question)
        self.assertEqual(response["generation"],"structured-recruiter-list")
        self.assertIn("Uber",response["answer"])
        self.assertIn("Amazon: 47.88 LPA",response["answer"])
        self.assertEqual(len(response["sources"]),1)

    def test_table_first_placement_page_returns_previous_batch_summary(self):
        hit={"text":"2025 Batch Placement Data\nTable:\nTotal Number of students placed till date | 214\nHighest Salary | 60.34 LPA\nAverage Salary | 6.78 LPA\nMedian Salary | 5 LPA\nTable:\nTotal Students | 298\nEligible Students | 286\nPlaced Students | 218\nHighest Salary till date | 22 LPA\nAverage Salary | 6.54 LPA\nMedian Salary | 5.75 LPA",
             "metadata":{"title":"Computer Engineering Placements","url":"https://computer.pccoepune.com/placements","source_key":"https://computer.pccoepune.com/placements","category":"Placements and careers","department":"Computer Engineering"},"rank_score":0.9}
        result=_format_placement_answer("What were the previous year Computer Engineering placements?",[hit])
        self.assertIsNotNone(result)
        self.assertIn("2025 Batch Placement Summary",result[0])
        self.assertIn("Students placed: 214",result[0])
        self.assertIn("Highest salary: 60.34 LPA",result[0])

    def test_faculty_profile_does_not_present_a_teaching_assistant_as_faculty_list(self):
        hit={"text":"FACULTY PROFILE\nNot Found\nMr. Rahul Salunkhe\nDesignation | Teaching Assistant","metadata":{"title":"Computer Engineering Faculty Profiles","url":"https://computer.pccoepune.com/faculty-profile","source_key":"https://computer.pccoepune.com/faculty-profile","category":"Faculty and official contacts","department":"Computer Engineering"},"rank_score":0.9}
        with patch("app.main.collection.get",return_value={"ids":["fixture"],"documents":[hit["text"]],"metadatas":[hit["metadata"]]}):
            result=_format_faculty_answer("List Computer Engineering department faculty",[hit])
        self.assertIsNotNone(result)
        self.assertIn("no parseable teacher cards",result[0])
        self.assertNotIn("Mr. Rahul Salunkhe",result[0])

    def test_faculty_roster_deduplicates_honorific_and_initial_variants(self):
        url="https://www.pccoepune.com/pdf/nba-records/Faculty-List-2023-to-2026-Mech.pdf"
        text=("Name | Designation | Qualification | Specialization | Currently Associated\n"
              "Dr. A. B. Example | Professor | PhD | Design | Yes\n"
              "Mr. A.B Example | Associate Professor | PhD | Design | Yes\n")
        meta={"title":"Faculty-List-2023-to-2026-Mech.pdf","url":url,"source_key":url,"type":"PDF","department":"Mechanical Engineering"}
        hit={"text":text,"metadata":meta,"rank_score":1.0}
        with patch("app.main.collection.get",return_value={"ids":["fixture"],"documents":[text],"metadatas":[meta]}):
            result=_format_faculty_answer("List of teachers of Mechanical department",[hit])
        self.assertIsNotNone(result)
        self.assertEqual(result[0].count("A. B. Example"),1)
        self.assertIn("Source: official PCCOE faculty records.",result[0])

    def test_faculty_refresh_reloads_full_source_when_fetch_adds_zero_chunks(self):
        url="https://computer.pccoepune.com/faculty-profile"
        meta={"title":"Computer Engineering Faculty Profiles","url":url,"source_key":url,"category":"Faculty and official contacts","department":"Computer Engineering","type":"HTML"}
        placeholder="FACULTY PROFILE\nNot Found"
        card="Dr. Ada Test\nDesignation | Assistant Professor\nEmail Id | ada.test@pccoepune.org"
        hit={"text":placeholder,"metadata":meta,"score":0.8,"rank_score":0.8}
        stored_placeholder={"documents":[placeholder],"metadatas":[meta]}
        stored_complete={"documents":[placeholder,card],"metadatas":[meta,meta]}
        with patch("app.main.knowledge_agent.retrieve",side_effect=[[hit],[hit]]), patch("app.main._refresh_retrieved_sources",return_value=False), patch("app.main.crawler.refresh_live_source",return_value=0), patch("app.main.collection.get",side_effect=[stored_placeholder,stored_complete]):
            result=answer("List names and contact of Computer Engineering teachers")
        self.assertEqual(result["generation"],"structured-faculty-roster")
        self.assertIn("Dr. Ada Test",result["answer"])
        self.assertIn("ada.test@pccoepune.org",result["answer"])

    def test_named_person_retrieval_adds_official_profile_search_queries(self):
        question="Who is Rahul Pitale? Can you give his personal page link?"
        queries=[]
        with patch.object(settings,"llm_provider","mock"), \
             patch("app.agent._model_query_variants",return_value=()), \
             patch("app.agent.search",side_effect=lambda query,limit=5:queries.append(query) or []):
            PCCOEKnowledgeAgent().retrieve(question,limit=5)
        self.assertIn("Rahul Pitale PCCOE faculty profile",queries)
        self.assertIn("Rahul Pitale official faculty designation",queries)

    def test_named_person_question_recognizes_typo_and_routes_to_fresh_profile(self):
        question="who i rahul pitale can you give his persoal page link"
        self.assertEqual(extract_named_person(question),"rahul pitale")
        self.assertTrue(is_person_profile_query(question))
        self.assertEqual(analyze_query(question)["topic"],"faculty")

        url="https://computer.pccoepune.com/faculty-profile"
        metadata={
            "title":"Computer Engineering Faculty Profile",
            "url":url,
            "source_key":url,
            "category":"Faculty and official contacts",
            "department":"Computer Engineering",
            "type":"HTML",
            "chunk":0,
        }
        retrieved={"text":"Mr. Rahul R. Pitale\nDesignation | Assistant Professor","metadata":metadata,"rank_score":0.8}
        fresh={"text":"Mr. Rahul R. Pitale\nDesignation | Assistant Professor","metadata":metadata,"rank_score":0.0}
        with patch.object(settings,"crawl_mode","on_demand_memory"), \
             patch("app.main.knowledge_agent.retrieve",return_value=[retrieved]), \
             patch("app.main._refresh_retrieved_sources"), \
             patch("app.main.search",return_value=[]), \
             patch("app.main.crawler.safe_url",return_value=True), \
             patch("app.main.crawler.refresh_live_source",return_value=1) as refresh, \
             patch("app.main.crawler.cached_source_hits",return_value=[fresh]) as cached, \
             patch("app.main._indexed_source_hits") as indexed:
            result=answer(question)

        self.assertEqual(result["generation"],"fresh-person-profile")
        self.assertIn("Rahul R. Pitale",result["answer"])
        self.assertIn("Assistant Professor",result["answer"])
        self.assertIn("does not show a separate personal website link",result["answer"])
        self.assertIn(url,result["answer"])
        refresh.assert_called_once()
        cached.assert_called_once_with(url)
        indexed.assert_not_called()

    def test_fee_formatter_separates_approved_fee_from_proposal(self):
        url="https://www.pccoepune.com/pdf/B.Tech-FRA-Fee-Proposal-2026-27.pdf"
        doc="Academic Year Fee Status Tuition Fee Development Fee Total Fee\nFee for Academic Year 2025-26 Approved 153044 22956 176000\nFee Proposed by College for AY 2026-27 Proposal Status Y and Proposed fee for 2026-27 Rs. 194717"
        meta={"title":"B.Tech-FRA-Fee-Proposal-2026-27.pdf","url":url,"source_key":url,"category":"Tuition and fees","type":"PDF","department":"Institution-wide","page":1}
        hit={"text":doc,"metadata":meta,"rank_score":0.9,"score":0.9}
        with patch("app.main.search",return_value=[hit]), patch("app.main.collection.get",return_value={"documents":[doc],"metadatas":[meta]}):
            result=_format_fee_answer("What is the annual engineering fee at PCCOE?",[hit])
        self.assertIsNotNone(result)
        self.assertIn("2025-2026: ₹176,000",result[0])
        self.assertIn("2026-27: ₹194,717",result[0])
        self.assertIn("approval is not established",result[0])


class RegressionFixTests(unittest.TestCase):
    def setUp(self):
        self.provider_patches=[
            patch.object(settings,"llm_provider","mock"),
            patch.object(settings,"gemini_api_key",""),
            patch.object(settings,"groq_api_key",""),
            patch.object(settings,"crawl_mode","persistent"),
        ]
        for provider_patch in self.provider_patches:
            provider_patch.start()

    def tearDown(self):
        for provider_patch in reversed(self.provider_patches):
            provider_patch.stop()

    def test_english_questions_are_not_rewritten_as_hindi(self):
        from app.agent import _looks_multilingual
        self.assertFalse(_looks_multilingual("what is the fee for me to pay for the first year"))
        self.assertFalse(_looks_multilingual("do you have a hostel"))

    def test_romanized_hindi_still_detected(self):
        from app.agent import _looks_multilingual, _fallback_english_query
        question="mess fees kitni aahe"
        self.assertTrue(_looks_multilingual(question))
        self.assertIn("how much",_fallback_english_query(question))

    def test_english_it_word_does_not_resolve_to_it_department(self):
        self.assertIsNone(resolve_department("Is it possible to change branch after first year?"))
        self.assertEqual(resolve_department("IT department HOD")[1],"Information Technology")
        self.assertEqual(resolve_department("B.Tech IT syllabus")[1],"Information Technology")

    def test_category_matches_whole_words_only(self):
        self.assertNotEqual(
            classify_category("https://www.pccoepune.com/certificate-courses.php","Certificate courses"),
            "Higher studies and research guidance",
        )
        self.assertNotEqual(
            classify_category("https://www.pccoepune.com/gre-coaching.php","Degree requirements"),
            "Certificates and administration",
        )
        self.assertEqual(
            classify_category("https://www.pccoepune.com/gre-coaching.php","GRE coaching"),
            "Higher studies and research guidance",
        )

    def test_devanagari_terms_are_searchable(self):
        from app.store import _terms
        self.assertIn("फी",_terms("फी भरायची आहे"))
        self.assertIn("fee",_terms("what is the fee for me"))

    def test_unicode_tokenization_and_keyword_rewrites_preserve_non_latin_terms(self):
        from app.agent import _keyword_query, _fallback_english_query
        terms=_terms("Где находится библиотека? أين المكتبة؟")
        self.assertIn("где",terms)
        self.assertIn("библиотека",terms)
        self.assertIn("أين",terms)
        self.assertIn("المكتبة",terms)
        self.assertIn("библиотека",_keyword_query("Где находится библиотека?"))
        self.assertIn("библиотека",_fallback_english_query("Где находится библиотека?"))

    def test_short_academic_terms_survive_tokenization(self):
        from app.store import _terms
        for term in ("fee","cap","erp"):
            self.assertIn(term,_terms(f"{term} details"))

    def test_failed_planner_call_is_not_cached_permanently(self):
        import app.agent as agent_module
        class Failing:
            def raise_for_status(self): raise agent_module.httpx.HTTPStatusError("429",request=None,response=Mock(status_code=429))
            def json(self): return {}
        class Succeeds:
            def raise_for_status(self): pass
            def json(self):
                return {"candidates":[{"content":{"parts":[{"text":json.dumps({"queries":["PCCOE fee structure"],"clarification":None})}]}}]}
        clock=[1000.0]
        with patch.object(settings,"llm_provider","gemini"), patch.object(settings,"gemini_api_key","k"), \
             patch.object(settings,"groq_api_key",""), \
             patch("app.agent.httpx.post",side_effect=[Failing(),Succeeds()]) as request, \
             patch("app.agent.time.monotonic",side_effect=lambda: clock[0]):
            _model_query_plan.cache_clear()
            first=_model_query_plan("What is the fee?")
            self.assertFalse(first[2])
            # Within the short failure window the provider is not hammered again.
            _model_query_plan("What is the fee?")
            self.assertEqual(request.call_count,1)
            # After the failure window the planner retries and succeeds.
            clock[0]+=120
            second=_model_query_plan("What is the fee?")
            self.assertTrue(second[2])
            self.assertEqual(request.call_count,2)
        _model_query_plan.cache_clear()

    def test_dns_failure_is_reported_for_retry_not_silently_dropped(self):
        from app.crawler import _url_rejection
        with patch.dict("app.crawler._dns_cache",{},clear=True), \
             patch("app.crawler.socket.getaddrinfo",side_effect=OSError("Name or service not known")):
            reason=_url_rejection("https://www.pccoepune.com/some-new-page.php")
        self.assertTrue(reason.startswith("DNS lookup failed"))
        self.assertIn("https://www.pccoepune.com/x",_retryable_urls([{"url":"https://www.pccoepune.com/x","error":reason}]))

    def test_windows_and_macos_dns_failures_are_retried(self):
        from app.crawler import _retryable_urls
        url="https://research.pccoepune.com/x"
        for message in (
            "[Errno 11001] getaddrinfo failed",
            "ConnectError: [Errno 11001] getaddrinfo failed",
            "[Errno -2] Name or service not known",
            "[Errno 8] nodename nor servname provided, or not known",
        ):
            self.assertEqual(_retryable_urls([{"url":url,"error":message}]),[url],message)
        # A genuine missing page remains terminal.
        self.assertEqual(_retryable_urls([{"url":url,"error":"HTTP 404"}]),[])

    def test_scanned_pdf_retries_after_ocr_provider_is_configured(self):
        url="https://www.pccoepune.com/fees.pdf"
        failure={"url":url,"error":"RuntimeError: Scanned PDF requires OCR, but no OCR provider is configured: fees.pdf"}
        with patch.object(settings,"gemini_api_key",""), patch.object(settings,"groq_api_key",""):
            self.assertEqual(_retryable_urls([failure]),[])
        with patch.object(settings,"groq_api_key","configured-for-test"):
            self.assertEqual(_retryable_urls([failure]),[url])

    def test_disallowed_domain_is_reported_with_reason(self):
        from app.crawler import _url_rejection
        self.assertEqual(_url_rejection("https://example.com/page"),"outside allowed domains")

    def test_crawler_scope_is_limited_to_pccoe_pune_and_its_departments(self):
        from app.crawler import _url_shape_problem
        for url in (
            "https://www.pccoepune.com/",
            "https://pccoepune.com/contact-us.php",
            "https://computer.pccoepune.com/syllabus",
            "https://mechanical.pccoepune.com/",
            "https://research.pccoepune.com/",
            "https://i-mace.pccoepune.com/",
            "https://sig.pccoepune.com/",
        ):
            self.assertIsNone(_url_shape_problem(url),url)
        for url in ("https://research-other.pccoepune.com/","https://sister-college.pccoepune.com/"):
            self.assertEqual(
                _url_shape_problem(url),
                "outside allowed PCCOE Pune hosts",
                url,
            )
        self.assertEqual(_url_shape_problem("https://www.pccoer.com/"),"outside allowed domains")


class FixPassTwoTests(unittest.TestCase):
    def setUp(self):
        self.provider_patches=[
            patch.object(settings,"llm_provider","mock"),
            patch.object(settings,"gemini_api_key",""),
            patch.object(settings,"groq_api_key",""),
            patch.object(settings,"crawl_mode","persistent"),
        ]
        for provider_patch in self.provider_patches:
            provider_patch.start()

    def tearDown(self):
        for provider_patch in reversed(self.provider_patches):
            provider_patch.stop()

    def test_groq_live_discovery_returns_results_instead_of_failing_on_missing_json_import(self):
        import app.main as main_module
        response=Mock()
        response.choices=[Mock(message=Mock(content=json.dumps({
            "answer":"The fee page lists the annual fee.",
            "sources":[{"title":"Fee structure","url":"https://www.pccoepune.com/fee-structure.php"}],
        })))]
        client=Mock()
        client.chat.completions.create.return_value=response
        with patch.object(settings,"groq_api_key","unit-test-key"), \
             patch("groq.Groq",return_value=client), \
             patch("app.crawler.safe_url",return_value=True), \
             patch("app.main._live_indexed_result",return_value={"sentinel":True}) as indexed:
            result=main_module._groq_live_web_answer("What is the fee?",[],["pccoepune.com"])
        self.assertEqual(result,{"sentinel":True})
        self.assertEqual(indexed.call_args.args[2],"The fee page lists the annual fee.")

    def test_footer_is_extracted_separately_and_removed_from_page_body(self):
        from bs4 import BeautifulSoup
        from app.crawler import extract_footer, extract_html
        html=("<html><body><main><h1>Admissions</h1><p>CAP round details.</p></main>"
              "<footer>Campus address: Pune 411044. Phone 020-000000.</footer></body></html>")
        soup=BeautifulSoup(html,"html.parser")
        footer=extract_footer(soup)
        body=extract_html(BeautifulSoup(html,"html.parser"),"https://www.pccoepune.com/")
        self.assertIn("Pune 411044",footer)
        self.assertIn("CAP round details",body)
        self.assertNotIn("Pune 411044",body)

    def test_transient_provider_errors_are_retried_with_a_cap(self):
        from app.resilience import call_with_retry
        calls=[]
        def flaky():
            calls.append(1)
            if len(calls)<3:
                raise httpx.HTTPStatusError("503",request=httpx.Request("POST","https://x"),response=httpx.Response(503))
            return "ok"
        with patch("app.resilience.time.sleep"):
            self.assertEqual(call_with_retry(flaky,attempts=3),"ok")
        self.assertEqual(len(calls),3)

    def test_non_transient_errors_and_planner_quota_errors_are_not_retried(self):
        from app.resilience import call_with_retry
        calls=[]
        def missing():
            calls.append(1)
            raise httpx.HTTPStatusError("404",request=httpx.Request("POST","https://x"),response=httpx.Response(404))
        with self.assertRaises(httpx.HTTPStatusError):
            call_with_retry(missing,attempts=3)
        self.assertEqual(len(calls),1)
        quota=[]
        def limited():
            quota.append(1)
            raise httpx.HTTPStatusError("429",request=httpx.Request("POST","https://x"),response=httpx.Response(429))
        with self.assertRaises(httpx.HTTPStatusError):
            call_with_retry(limited,attempts=3,retry_rate_limit=False)
        self.assertEqual(len(quota),1)

    def test_answer_scoring_fails_unscored_and_fallback_answers(self):
        from app.evaluate_answers import score_answer, summarize
        item={"id":"x","must_include":[["1,200","1200"],["Computer"]],"must_not_include":["Mechanical"]}
        good={"answer":"Computer fee is 1,200 per year [1]","sources":[{"url":"u"}],"fallback":False,"generation":"model"}
        weak={"answer":"Mechanical fee is 900","sources":[],"fallback":True,"generation":"extractive-fallback"}
        self.assertTrue(score_answer(item,good)["passed"])
        self.assertFalse(score_answer(item,weak)["passed"])
        unscored=summarize([score_answer({"id":"u","must_include":[]},good)])
        self.assertEqual(unscored["scored"],0)
        self.assertIsNone(unscored["pass_rate_scored"])


if __name__=="__main__":
    unittest.main()
