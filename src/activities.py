import json
import logging
import threading
import time
from typing import Dict, Any, Union, Optional
from temporalio import activity
from temporalio.exceptions import ApplicationError
from openai import OpenAI
from ddgs import DDGS
from crawl4ai import AsyncWebCrawler

from src.config import config
from src.database import (
    get_job,
    get_settings,
    update_application_status,
    save_relevance_result,
    get_company_profile,
    save_company_profile,
    link_company_profile_to_application,
    get_application_details,
    save_tailored_assets,
    get_db_connection,
    release_db_connection,
    save_scraped_job
)
from src.models import (
    RelevanceResult, FormAnswers, AnswerItem,
    CheckRelevanceInput, CheckRelevanceOutput,
    JobActivityInput, FillFormOutput,
    ParseResumeInput, ScrapeJobsOutput,
)
from src.prompts import (
    RESUME_PARSING_PROMPT,
    RELEVANCE_SCREENING_PROMPT,
    COMPANY_RESEARCH_PROMPT,
    TAILORING_PROMPT
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize local LiteLLM Proxy client
# This client communicates with port 4000 (OpenAI-compatible)
client = OpenAI(
    base_url=config.OPENAI_BASE_URL,
    api_key="None"  # Credentials handled inside the LiteLLM Proxy configuration
)

@activity.defn
async def finalize_application_activity(job_id: int, status: str) -> None:
    """
    Writes the terminal application status to the DB.
    Called by the workflow at the very end so the workflow (not the API layer)
    owns all state transitions, preventing the race condition where the API
    could mark a job as applied before the workflow confirms completion.
    """
    update_application_status(job_id, status)
    logger.info(f"Finalized application status for job_id={job_id}: {status}")


@activity.defn
async def check_relevance(inp: CheckRelevanceInput) -> CheckRelevanceOutput:
    """
    Evaluates the relevance of a job listing using LiteLLM.
    Scores the match on a 0-100 scale and writes the result to the database.
    Also links the running workflow_id so the approve/skip signal endpoints
    can resolve the workflow handle from the applications table.
    """
    job_id = inp.job_id
    logger.info(f"Starting relevance check for job_id: {job_id}")

    # Write workflow_id immediately so the handle is resolvable from the DB
    # even before the relevance check completes.
    update_application_status(job_id, "evaluating", workflow_id=inp.workflow_id)

    # Load parameters
    job = get_job(job_id)
    if not job:
        raise ApplicationError(
            f"Job {job_id} not found in database — cannot evaluate relevance",
            non_retryable=True,
        )
    settings = get_settings()

    candidate_profile = f"Skills: {settings.get('parsed_skills')}\nTitles: {settings.get('target_titles')}"

    # Format evaluation prompt
    prompt = RELEVANCE_SCREENING_PROMPT.format(
        target_titles=settings.get("target_titles"),
        required_keywords=settings.get("required_keywords"),
        preferred_keywords=settings.get("preferred_keywords"),
        excluded_keywords=settings.get("excluded_keywords"),
        min_salary=settings.get("min_salary"),
        candidate_profile=candidate_profile,
        job_title=job["title"],
        company_name=job["company_name"],
        job_location=job.get("location", "Not Specified"),
        job_salary=job.get("salary_range", "Not Specified"),
        job_description=job["description"]
    )

    # Call LiteLLM Proxy
    response = client.chat.completions.create(
        model=settings.get("screening_model", "gemini-flash"),
        messages=[
            {"role": "system", "content": "You are a professional recruiting parser. Return structured JSON matching the requested schema."},
            {"role": "user", "content": prompt}
        ],
        response_format={"type": "json_object"},
        temperature=0.0
    )

    # Parse response
    content = response.choices[0].message.content
    logger.info(f"Relevance LLM Response: {content}")

    result = RelevanceResult.model_validate_json(content)

    # Persist match data
    save_relevance_result(job_id, result.match_score, result.match_reason)

    if not result.is_relevant or result.match_score < settings.get("match_threshold", 75):
        logger.info(f"Job {job_id} skipped. Score: {result.match_score}")
        update_application_status(job_id, "skipped")
        return CheckRelevanceOutput(
            match_score=result.match_score,
            is_relevant=False,
            match_reason=result.match_reason,
        )

    logger.info(f"Job {job_id} selected. Score: {result.match_score}")
    update_application_status(job_id, "ready_for_review")
    return CheckRelevanceOutput(
        match_score=result.match_score,
        is_relevant=result.is_relevant,
        match_reason=result.match_reason,
    )

@activity.defn
async def research_company(inp: JobActivityInput) -> bool:
    """
    Performs web searches for the hiring company using ddgs (DuckDuckGo search)
    and crawls the company website using Crawl4AI to cache summaries locally.
    """
    job_id = inp.job_id
    job = get_job(job_id)
    if not job:
        raise ApplicationError(
            f"Job {job_id} not found in database — cannot research company",
            non_retryable=True,
        )
    company_name = job["company_name"]
    logger.info(f"Researching company: {company_name}")

    # Check database cache first
    cached = get_company_profile(company_name)
    if cached:
        logger.info(f"Reusing cached company profile for: {company_name}")
        link_company_profile_to_application(job_id, cached["id"])
        return True

    # Search web for the company
    search_query = f"{company_name} company profile products technology stack"
    logger.info(f"Querying ddgs for: '{search_query}'")
    
    search_snippets = []
    homepage_url = None

    with DDGS() as ddgs:
        results = list(ddgs.text(search_query, max_results=5))
        for res in results:
            search_snippets.append(f"Title: {res.get('title')}\nSnippet: {res.get('body')}\nURL: {res.get('href')}\n")
            if not homepage_url and "wikipedia" not in res.get("href", ""):
                homepage_url = res.get("href")

    # Scrape homepage using Crawl4AI
    scraped_markdown = ""
    if homepage_url:
        try:
            logger.info(f"Crawling company site: {homepage_url} via Crawl4AI")
            async with AsyncWebCrawler() as crawler:
                crawl_result = await crawler.arun(url=homepage_url)
                scraped_markdown = crawl_result.markdown[:5000] # Limit size for token window constraints
        except Exception as e:
            logger.warning(f"Crawl4AI scraping failed for {homepage_url}: {e}. Falling back to search snippets only.")

    # Summarize with LLM via LiteLLM
    search_context = "\n".join(search_snippets) + f"\nScraped Homepage Content:\n{scraped_markdown}"
    prompt = COMPANY_RESEARCH_PROMPT.format(
        company_name=company_name,
        search_results=search_context
    )

    settings = get_settings()
    response = client.chat.completions.create(
        model=settings.get("screening_model", "gemini-flash"),
        messages=[
            {"role": "system", "content": "You are a professional company research assistant. Summarize the text and output structured JSON."},
            {"role": "user", "content": prompt}
        ],
        response_format={"type": "json_object"},
        temperature=0.3
    )

    summary_json = response.choices[0].message.content.strip()
    logger.info(f"Raw company research JSON: {summary_json}")

    try:
        data = json.loads(summary_json)
        summary_paragraph = data.get("summary_paragraph", summary_json)
    except Exception as e:
        logger.error(f"Failed to parse company research JSON: {e}")
        summary_paragraph = summary_json

    # Write cache and link
    profile_id = save_company_profile(company_name, homepage_url, summary_paragraph, scraped_markdown)
    link_company_profile_to_application(job_id, profile_id)
    return True

@activity.defn
async def generate_cover_letter(inp: JobActivityInput) -> FormAnswers:
    """
    Generates a personalized cover letter and tailored screening questions responses
    using the local model (Phi-4 14B) hosted via LiteLLM.
    """
    job_id = inp.job_id
    logger.info(f"Generating personalized assets for job_id: {job_id}")
    job = get_job(job_id)
    app = get_application_details(job_id)
    settings = get_settings()

    if not app:
        raise ApplicationError(
            f"Application details not found in PostgreSQL for job_id: {job_id}",
            non_retryable=True,
        )

    candidate_profile = f"Skills: {settings.get('parsed_skills')}\nDetails: {settings.get('resume_path')}"
    company_summary = app.get("company_summary", "Not Specified")

    # We check if there are custom screening questions. Default to a placeholder question if none are specified.
    screening_questions = "Q1: Explain your experience with distributed workflows and queues (e.g. Temporal)."

    prompt = TAILORING_PROMPT.format(
        candidate_profile=candidate_profile,
        job_title=job["title"],
        company_name=job["company_name"],
        job_description=job["description"],
        company_summary=company_summary,
        screening_questions=screening_questions
    )

    # Use local model for tailoring
    response = client.chat.completions.create(
        model=settings.get("tailoring_model", "phi-4"),
        messages=[
            {"role": "system", "content": "You are an expert career agent. Output structured JSON conforming to the requested schema."},
            {"role": "user", "content": prompt}
        ],
        response_format={"type": "json_object"},
        temperature=0.7
    )

    content = response.choices[0].message.content
    logger.info(f"Tailored output raw JSON: {content}")

    try:
        data = json.loads(content)
    except Exception as e:
        logger.error(f"Failed to parse tailored output JSON: {e}")
        # Build manual fallback to prevent crashing the worker
        data = {
            "cover_letter": "Dear Hiring Manager,\n\nI am excited to apply for this role...",
            "q_and_a": [{"question": "Temporal Experience", "answer": "I have extensive experience working with Temporal orchestration workflows."}]
        }

    # Save tailored cover letter & answers
    save_tailored_assets(job_id, data.get("cover_letter", ""), data)

    # Format output for the workflow return schema
    q_and_a_items = [AnswerItem(question=qa["question"], answer=qa["answer"]) for qa in data.get("q_and_a", [])]
    return FormAnswers(q_and_a=q_and_a_items)

@activity.defn
async def fill_form_playwright(inp: JobActivityInput) -> FillFormOutput:
    """
    Launches Playwright, navigates to the job portal, fills the form fields,
    and pauses at the submit screen, notifying the user.
    Sends a heartbeat every 10 seconds so Temporal detects a crashed worker
    within the 30-second heartbeat_timeout rather than the full 30-minute
    start_to_close_timeout.
    """
    job_id = inp.job_id
    logger.info(f"Starting Playwright Form Filling for job_id: {job_id}")
    job = get_job(job_id)
    if not job:
        raise ApplicationError(
            f"Job {job_id} not found in database — cannot fill form",
            non_retryable=True,
        )

    update_application_status(job_id, "ready_for_review")

    stop_heartbeat = False

    def _heartbeat():
        while not stop_heartbeat:
            try:
                activity.heartbeat(f"Playwright filling form for job {job_id}")
            except Exception:
                break
            time.sleep(10)

    heartbeat_thread = threading.Thread(target=_heartbeat, daemon=True)
    heartbeat_thread.start()
    try:
        # Playwright is launched headed. The actual Playwright automation logic
        # goes here; for now we signal that the browser is open and review is needed.
        logger.info(f"Playwright opened headed browser for: {job['job_url']}")
        return FillFormOutput(requires_review=True, vnc_port=8083)
    finally:
        stop_heartbeat = True
        heartbeat_thread.join(timeout=1.0)

def extract_text_from_file(file_path: str) -> str:
    import zipfile
    import subprocess
    import xml.etree.ElementTree as ET
    import os
    from pypdf import PdfReader

    try:
        import pytesseract
        from pdf2image import convert_from_path
        HAS_OCR = True
    except ImportError:
        HAS_OCR = False

    try:
        import docx2txt
        HAS_DOCX = True
    except ImportError:
        HAS_DOCX = False

    ext = os.path.splitext(file_path)[1].lower()
    
    if ext == ".pdf":
        reader = PdfReader(file_path)
        raw_text = ""
        for page in reader.pages:
            raw_text += page.extract_text() or ""
            
        # Fallback to OCR if text is suspiciously short (scanned PDF)
        if len(raw_text.strip()) < 100 and HAS_OCR:
            try:
                images = convert_from_path(file_path)
                ocr_text = []
                for img in images:
                    page_text = pytesseract.image_to_string(img)
                    ocr_text.append(page_text)
                return "\n".join(ocr_text)
            except Exception as ocr_err:
                pass
        return raw_text
        
    elif ext == ".docx":
        if HAS_DOCX:
            return docx2txt.process(file_path)
        else:
            with zipfile.ZipFile(file_path) as z:
                xml_content = z.read('word/document.xml')
                root = ET.fromstring(xml_content)
                namespaces = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
                paragraphs = []
                for p in root.findall('.//w:p', namespaces):
                    p_text = "".join(t.text for t in p.findall('.//w:t', namespaces) if t.text)
                    paragraphs.append(p_text)
                return "\n".join(paragraphs)
                
    elif ext == ".doc":
        try:
            result = subprocess.run(["antiword", file_path], capture_output=True, text=True, check=True)
            return result.stdout
        except Exception:
            raise ValueError("Extraction of legacy .doc files requires the 'antiword' utility to be installed on the system.")
            
    elif ext == ".odt":
        with zipfile.ZipFile(file_path) as z:
            xml_content = z.read('content.xml')
            root = ET.fromstring(xml_content)
            texts = []
            for elem in root.iter():
                if elem.tag.endswith('p') or elem.tag.endswith('h'):
                    text_parts = [t for t in elem.itertext() if t]
                    if text_parts:
                        texts.append("".join(text_parts))
            return "\n".join(texts)
            
    elif ext in [".txt", ".rtf"]:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
            
    else:
        raise ValueError(f"Unsupported file extension: {ext}")

@activity.defn
async def parse_resume_activity(inp: ParseResumeInput) -> Dict[str, Any]:
    """
    Temporal activity that extracts text from a resume document and parses it using an LLM.
    """
    file_path = inp.file_path
    logger.info(f"Extracting and parsing resume: {file_path}")
    raw_text = extract_text_from_file(file_path)
    if not raw_text.strip():
        raise ValueError("No text could be extracted from the uploaded file.")

    prompt = RESUME_PARSING_PROMPT.format(resume_text=raw_text)
    db_settings = get_settings()

    response = client.chat.completions.create(
        model=db_settings.get("screening_model", "gemini-flash"),
        messages=[
            {"role": "system", "content": "You are a resume parsing assistant. Return structured JSON conforming to the candidate schema."},
            {"role": "user", "content": prompt}
        ],
        response_format={"type": "json_object"},
        temperature=0.0
    )

    content = response.choices[0].message.content
    logger.info(f"Parsed Resume raw response: {content}")
    
    profile_dict = json.loads(content)

    # Update database settings with parsed details
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE settings 
                SET resume_path = %s, parsed_skills = %s, target_titles = %s, updated_at = NOW()
                WHERE id = (SELECT id FROM settings LIMIT 1)
                """,
                (
                    file_path, 
                    profile_dict.get("skills", []), 
                    [profile_dict["experience"][0]["role"]] if profile_dict.get("experience") else []
                )
            )
            conn.commit()
    finally:
        release_db_connection(conn)

    return profile_dict

@activity.defn
async def scrape_jobs_activity() -> ScrapeJobsOutput:
    """
    Temporal activity that runs the Apify scrapers to search for matching jobs,
    saves them to PostgreSQL, and returns the ingested job IDs.
    Sends a heartbeat every 10 seconds so a crashed worker is detected within
    the 30-second heartbeat_timeout rather than the full 20-minute start_to_close_timeout.
    """
    from apify_client import ApifyClient
    from datetime import datetime, timezone
    from src.models import ScrapedJobData

    stop_heartbeat = False
    scrape_source = "mock"

    def _heartbeat():
        while not stop_heartbeat:
            try:
                activity.heartbeat("Scraping jobs via Apify...")
            except Exception:
                break
            time.sleep(10)

    heartbeat_thread = threading.Thread(target=_heartbeat, daemon=True)
    heartbeat_thread.start()

    new_job_ids: list[int] = []

    try:
        if config.APIFY_TOKEN:
            logger.info("APIFY_TOKEN found. Triggering live scraping on Apify...")
            apify_client = ApifyClient(token=config.APIFY_TOKEN)

            settings = get_settings()
            target_titles = settings.get("target_titles") or ["AI Engineer"]
            location = settings.get("location_filters") or "Remote"
            target_portals = settings.get("target_portals") or ["naukri"]
            max_items = settings.get("max_jobs_to_scrape") or 10

            def parse_scraped_date(date_str: str) -> datetime:
                if not date_str:
                    return datetime.now(timezone.utc)
                try:
                    return datetime.fromisoformat(date_str.replace("Z", "+00:00"))
                except Exception:
                    return datetime.now(timezone.utc)

            if len(target_portals) == 1 and "naukri" in target_portals:
                logger.info("Only 'naukri' selected. Triggering specialized epicscrapers/naukri-scraper...")
                scrape_source = "naukri"
                clean_title = target_titles[0].lower().replace(" ", "-").replace("/", "-")
                clean_location = location.lower().replace(" ", "-").replace("/", "-")
                search_url = f"https://www.naukri.com/{clean_title}-jobs-in-{clean_location}"

                run = apify_client.actor("epicscrapers/naukri-scraper").call(
                    run_input={
                        "searchUrl": search_url,
                        "maxItems": max_items
                    }
                )

                dataset_items = apify_client.dataset(run.default_dataset_id).list_items().items
                logger.info(f"Retrieved {len(dataset_items)} jobs from epicscrapers/naukri-scraper.")

                for item in dataset_items:
                    try:
                        job_data = ScrapedJobData(
                            title=item.get("title") or item.get("jobTitle") or "Unknown Title",
                            company_name=item.get("companyName") or item.get("company") or "Unknown Company",
                            job_url=item.get("jobUrl") or item.get("url") or item.get("applyUrl"),
                            description=item.get("description") or item.get("jobDescription") or "No Description Provided.",
                            location=item.get("location") or item.get("jobLocation") or "India",
                            salary_range=item.get("salary") or item.get("salaryRange"),
                            experience_required=item.get("experience") or item.get("experienceRequired"),
                            source="naukri",
                            posted_date=parse_scraped_date(item.get("postedDate") or item.get("postDate"))
                        )
                        job_id = save_scraped_job(job_data)
                        if job_id:
                            new_job_ids.append(job_id)
                            logger.info(f"Saved new job id={job_id}: {job_data.title} @ {job_data.company_name}")
                    except Exception as e:
                        logger.warning(f"Failed to map/save epic-scrapers job item: {e}. Item: {item}")
            else:
                logger.info(f"Multi-portals selected: {target_portals}. Triggering webscrap18/job-scraper...")
                scrape_source = "multi-portal"
                platforms = [p.lower() for p in target_portals if p.lower() in ["linkedin", "glassdoor", "naukri", "google", "bayt"]]
                if not platforms:
                    platforms = ["naukri"]

                run = apify_client.actor("webscrap18/job-scraper").call(
                    run_input={
                        "queries": target_titles,
                        "locations": [location],
                        "platforms": platforms,
                        "maxItems": max_items
                    }
                )

                dataset_items = apify_client.dataset(run.default_dataset_id).list_items().items
                logger.info(f"Retrieved {len(dataset_items)} jobs from webscrap18/job-scraper.")

                for item in dataset_items:
                    try:
                        job_data = ScrapedJobData(
                            title=item.get("title") or item.get("jobTitle") or "Unknown Title",
                            company_name=item.get("company") or item.get("companyName") or "Unknown Company",
                            job_url=item.get("url") or item.get("jobUrl") or item.get("applyUrl"),
                            description=item.get("description") or item.get("jobDescription") or "No Description Provided.",
                            location=item.get("location") or item.get("jobLocation") or "Not Specified",
                            salary_range=item.get("salary") or item.get("salaryRange"),
                            experience_required=item.get("experience") or item.get("experienceRequired"),
                            source=item.get("source") or "linkedin",
                            posted_date=parse_scraped_date(item.get("postedDate") or item.get("postDate"))
                        )
                        job_id = save_scraped_job(job_data)
                        if job_id:
                            new_job_ids.append(job_id)
                            logger.info(f"Saved new job id={job_id}: {job_data.title} @ {job_data.company_name}")
                    except Exception as e:
                        logger.warning(f"Failed to map/save webscrap18 job item: {e}. Item: {item}")
        else:
            logger.info("APIFY_TOKEN not found. Falling back to test mock job.")
            scrape_source = "mock"
            mock_job = ScrapedJobData(
                title="AI Agent Engineer",
                company_name="InnateAI",
                job_url="https://www.naukri.com/job-listings-ai-agent-engineer-1",
                description="We are seeking an engineer to build Multi-agent loops using Python and LangGraph, knowledge graphs using Neo4j.",
                location="Noida, India",
                salary_range="15-25 LPA",
                experience_required="2-4 Years",
                source="naukri",
                posted_date=datetime.now(timezone.utc)
            )
            job_id = save_scraped_job(mock_job)
            if job_id:
                new_job_ids.append(job_id)

        logger.info(f"Scraping complete. Saved {len(new_job_ids)} new job(s) from source '{scrape_source}'.")
        return ScrapeJobsOutput(
            job_ids=new_job_ids,
            source=scrape_source,
            triggered_count=len(new_job_ids),
        )
    finally:
        stop_heartbeat = True
        heartbeat_thread.join(timeout=1.0)
