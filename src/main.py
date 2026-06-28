import os
import json
import logging
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, Request, Form, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import EmailStr
import uvicorn
from pypdf import PdfReader
from openai import OpenAI
from temporalio.client import Client
from apify_client import ApifyClient

from src.config import config
from src.database import (
    get_db_connection,
    release_db_connection,
    get_settings,
    save_scraped_job,
    update_application_status
)
from src.models import ProfileData, ScrapedJobData
from src.prompts import RESUME_PARSING_PROMPT
from src.workflows import ApplyJobWorkflow

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Job Applier Platform")

# Ensure static and template directories exist before mounting
os.makedirs("src/static/css", exist_ok=True)
os.makedirs("src/static/js", exist_ok=True)
os.makedirs("src/templates", exist_ok=True)

# Mount static files and templates
app.mount("/static", StaticFiles(directory="src/static"), name="static")
templates = Jinja2Templates(directory="src/templates")

# Initialize LiteLLM Proxy client
litellm_client = OpenAI(
    base_url=config.OPENAI_BASE_URL,
    api_key="None"
)

# Async Temporal client loader
_temporal_client: Optional[Client] = None

async def get_temporal_client() -> Client:
    global _temporal_client
    if _temporal_client is None:
        logger.info(f"Connecting FastAPI to Temporal server at: {config.TEMPORAL_URL}")
        _temporal_client = await Client.connect(config.TEMPORAL_URL)
    return _temporal_client

@app.get("/", response_class=HTMLResponse)
async def read_dashboard(request: Request) -> HTMLResponse:
    """
    Renders the main dashboard queue page.
    """
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            # Fetch summary stats
            cur.execute("SELECT COUNT(*) FROM jobs")
            total_jobs = cur.fetchone()[0]

            cur.execute("SELECT COUNT(*) FROM applications WHERE status = 'ready_for_review'")
            pending_review = cur.fetchone()[0]

            cur.execute("SELECT COUNT(*) FROM applications WHERE status = 'applied'")
            applied_jobs = cur.fetchone()[0]

            cur.execute("SELECT COUNT(*) FROM applications WHERE status = 'skipped'")
            skipped_jobs = cur.fetchone()[0]

        return templates.TemplateResponse(
            request,
            "index.html", 
            {
                "total_jobs": total_jobs,
                "pending_review": pending_review,
                "applied_jobs": applied_jobs,
                "skipped_jobs": skipped_jobs
            }
        )
    finally:
        release_db_connection(conn)

@app.get("/settings", response_class=HTMLResponse)
async def read_settings(request: Request) -> HTMLResponse:
    """
    Renders the settings configuration view.
    """
    db_settings = get_settings()
    return templates.TemplateResponse(
        request,
        "settings.html",
        {
            "settings": db_settings
        }
    )

@app.post("/settings")
async def update_settings_form(
    target_titles: str = Form(...),
    required_keywords: str = Form(...),
    preferred_keywords: str = Form(...),
    excluded_keywords: str = Form(...),
    min_salary: int = Form(...),
    match_threshold: int = Form(...),
    location_filters: str = Form(...),
    experience_level: str = Form(...),
    screening_model: str = Form("gemini-flash"),
    tailoring_model: str = Form("phi-4"),
    webhook_url: str = Form(""),
    max_jobs_to_scrape: int = Form(10)
) -> JSONResponse:
    """
    Updates configuration match criteria parameters.
    """
    conn = get_db_connection()
    try:
        # Parse comma-separated text blocks into lists
        titles_list = [t.strip() for t in target_titles.split(",") if t.strip()]
        req_list = [r.strip() for r in required_keywords.split(",") if r.strip()]
        pref_list = [p.strip() for p in preferred_keywords.split(",") if p.strip()]
        excl_list = [e.strip() for e in excluded_keywords.split(",") if e.strip()]

        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE settings 
                SET target_titles = %s, required_keywords = %s, preferred_keywords = %s, excluded_keywords = %s,
                    min_salary = %s, match_threshold = %s, location_filters = %s, experience_level = %s, 
                    screening_model = %s, tailoring_model = %s, webhook_url = %s, max_jobs_to_scrape = %s, updated_at = NOW()
                WHERE id = (SELECT id FROM settings LIMIT 1)
                """
                , (titles_list, req_list, pref_list, excl_list, min_salary, match_threshold, location_filters, experience_level, screening_model, tailoring_model, webhook_url, max_jobs_to_scrape)
            )
            conn.commit()
        return JSONResponse(content={"status": "settings updated successfully"})
    except Exception as e:
        conn.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        release_db_connection(conn)

def extract_text_from_file(file_path: str) -> str:
    import zipfile
    import subprocess
    import xml.etree.ElementTree as ET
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


@app.post("/upload-resume")
async def upload_resume(file: UploadFile = File(...)) -> ProfileData:
    """
    Receives various resume document files, extracts text locally, and parses it into a Pydantic structure using Gemini.
    """
    allowed_extensions = [".pdf", ".docx", ".doc", ".odt", ".txt", ".rtf"]
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported file format. Supported formats: {', '.join(allowed_extensions)}"
        )

    try:
        # Save file temporarily
        os.makedirs("uploads", exist_ok=True)
        file_path = os.path.join("uploads", file.filename)
        with open(file_path, "wb") as f:
            f.write(await file.read())

        # Extract text using multi-format extractor
        raw_text = extract_text_from_file(file_path)

        if not raw_text.strip():
            raise ValueError("No text could be extracted from the uploaded file.")

        # Parse text into Pydantic schema using LLM
        prompt = RESUME_PARSING_PROMPT.format(resume_text=raw_text)
        db_settings = get_settings()

        response = litellm_client.chat.completions.create(
            model=db_settings.get("screening_model", "gemini-flash"),
            messages=[
                {"role": "system", "content": "You are a resume parsing assistant. Return structured JSON conforming to the candidate schema."},
                {"role": "user", "content": prompt}
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "ProfileData",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "email": {"type": "string"},
                            "phone": {"type": "string"},
                            "links": {
                                "type": "object",
                                "properties": {
                                    "linkedin": {"type": "string"},
                                    "github": {"type": "string"},
                                    "portfolio": {"type": "string"}
                                },
                                "required": ["linkedin", "github", "portfolio"],
                                "additionalProperties": False
                            },
                            "skills": {
                                "type": "array",
                                "items": {"type": "string"}
                            },
                            "experience": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "role": {"type": "string"},
                                        "company": {"type": "string"},
                                        "duration": {"type": "string"},
                                        "highlights": {
                                            "type": "array",
                                            "items": {"type": "string"}
                                        }
                                    },
                                    "required": ["role", "company", "duration", "highlights"],
                                    "additionalProperties": False
                                }
                            }
                        },
                        "required": ["name", "email", "phone", "links", "skills", "experience"],
                        "additionalProperties": False
                    }
                }
            },
            temperature=0.0
        )

        content = response.choices[0].message.content
        logger.info(f"Parsed Resume raw response: {content}")

        profile = ProfileData.model_validate_json(content)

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
                    (file_path, profile.skills, [profile.experience[0].role] if profile.experience else [])
                )
                conn.commit()
        finally:
            release_db_connection(conn)

        return profile
    except Exception as e:
        logger.error(f"Error parsing resume PDF: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to process resume: {str(e)}")

@app.get("/jobs/queue")
async def get_jobs_queue() -> List[Dict[str, Any]]:
    """
    Retrieves matched jobs ready for user submission or VNC reviews.
    """
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT j.id, j.title, j.company_name, j.job_url, j.location, a.match_score, a.match_reason, a.cover_letter, a.form_answers
                FROM jobs j
                JOIN applications a ON j.id = a.job_id
                WHERE a.status = 'ready_for_review'
                ORDER BY a.match_score DESC
                """
            )
            rows = cur.fetchall()
            results = []
            for row in rows:
                results.append({
                    "id": row[0],
                    "title": row[1],
                    "company_name": row[2],
                    "job_url": row[3],
                    "location": row[4],
                    "match_score": row[5],
                    "match_reason": row[6],
                    "cover_letter": row[7],
                    "form_answers": row[8]
                })
            return results
    finally:
        release_db_connection(conn)

@app.post("/jobs/{job_id}/approve")
async def approve_job(job_id: int) -> Dict[str, str]:
    """
    Sends an approval Signal to the corresponding Temporal workflow instance.
    """
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT workflow_id FROM applications WHERE job_id = %s", (job_id,))
            row = cur.fetchone()
            if row is None or not row[0]:
                raise HTTPException(status_code=404, detail="Active workflow not found for this application.")
            workflow_id = row[0]

        # Connect to temporal client and send signal
        client = await get_temporal_client()
        handle = client.get_workflow_handle(workflow_id)
        # Send user approval signal
        await handle.signal(ApplyJobWorkflow.user_approve_submission, True)
        
        # Manually update state in DB
        update_application_status(job_id, "applied")
        return {"status": "submission approved and workflow completed"}
    except Exception as e:
        logger.error(f"Error signaling approval for job {job_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        release_db_connection(conn)

@app.post("/jobs/{job_id}/skip")
async def skip_job(job_id: int) -> Dict[str, str]:
    """
    Terminates the application, marking status as skipped and canceling workflow.
    """
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT workflow_id FROM applications WHERE job_id = %s", (job_id,))
            row = cur.fetchone()
            workflow_id = row[0] if row else None

        if workflow_id:
            client = await get_temporal_client()
            handle = client.get_workflow_handle(workflow_id)
            await handle.signal(ApplyJobWorkflow.user_approve_submission, False)

        update_application_status(job_id, "skipped")
        return {"status": "job skipped"}
    except Exception as e:
        logger.error(f"Error signaling skip for job {job_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        release_db_connection(conn)

@app.post("/scrape/trigger")
async def trigger_scrape() -> Dict[str, str]:
    """
    Triggers scraping logic. If APIFY_TOKEN is set, it checks target_portals.
    For specialized Naukri scrapes, it uses epic-scrapers/naukri-scraper.
    If multiple portals are selected, it falls back to webscrap18/job-scraper.
    If APIFY_TOKEN is not set, it falls back to mock jobs.
    """
    try:
        jobs_to_ingest: List[ScrapedJobData] = []
        
        if config.APIFY_TOKEN:
            logger.info("APIFY_TOKEN found. Triggering live scraping on Apify...")
            apify_client = ApifyClient(token=config.APIFY_TOKEN)
            
            # Fetch target criteria from settings
            settings = get_settings()
            target_titles = settings.get("target_titles") or ["AI Engineer"]
            location = settings.get("location_filters") or "Remote"
            target_portals = settings.get("target_portals") or ["naukri"]
            max_items = settings.get("max_jobs_to_scrape") or 10
            
            # Normalization helper for dates
            def parse_scraped_date(date_str: Optional[str]) -> datetime:
                if not date_str:
                    from datetime import datetime, timezone
                    return datetime.now(timezone.utc)
                try:
                    from datetime import datetime
                    return datetime.fromisoformat(date_str.replace("Z", "+00:00"))
                except:
                    from datetime import datetime, timezone
                    return datetime.now(timezone.utc)

            # Route based on selected portals toggle
            if len(target_portals) == 1 and "naukri" in target_portals:
                logger.info("Only 'naukri' selected. Triggering specialized epic-scrapers/naukri-scraper...")
                clean_title = target_titles[0].lower().replace(" ", "-").replace("/", "-")
                clean_location = location.lower().replace(" ", "-").replace("/", "-")
                search_url = f"https://www.naukri.com/{clean_title}-jobs-in-{clean_location}"
                
                run = apify_client.actor("epic-scrapers/naukri-scraper").call(
                    run_input={
                        "searchUrl": search_url,
                        "maxItems": max_items
                    }
                )
                
                dataset_items = apify_client.dataset(run["defaultDatasetId"]).list_items().items
                logger.info(f"Retrieved {len(dataset_items)} jobs from epic-scrapers/naukri-scraper.")
                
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
                        jobs_to_ingest.append(job_data)
                    except Exception as e:
                        logger.warning(f"Failed to map epic-scrapers job item: {e}. Item: {item}")
            else:
                logger.info(f"Multi-portals selected: {target_portals}. Triggering webscrap18/job-scraper...")
                # Map standard platforms matching webscrap18 query schemas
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
                
                dataset_items = apify_client.dataset(run["defaultDatasetId"]).list_items().items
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
                        jobs_to_ingest.append(job_data)
                    except Exception as e:
                        logger.warning(f"Failed to map webscrap18 job item: {e}. Item: {item}")
        else:
            logger.info("APIFY_TOKEN not found. Falling back to test mock job.")
            jobs_to_ingest = [
                ScrapedJobData(
                    title="AI Agent Engineer",
                    company_name="InnateAI",
                    job_url="https://www.naukri.com/job-listings-ai-agent-engineer-1",
                    description="We are seeking an engineer to build Multi-agent loops using Python and LangGraph, knowledge graphs using Neo4j.",
                    location="Noida, India",
                    salary_range="15-25 LPA",
                    experience_required="2-4 Years",
                    source="naukri",
                    posted_date="2026-06-27T10:00:00Z"
                )
            ]

        # Trigger temporal workflows for ingested jobs
        client = await get_temporal_client()
        started_count = 0
        
        for job in jobs_to_ingest:
            job_id = save_scraped_job(job)
            if job_id:
                workflow_id = f"apply-job-workflow-{job_id}"
                await client.start_workflow(
                    "ApplyJobWorkflow",
                    job_id,
                    id=workflow_id,
                    task_queue="job-applier-task-queue"
                )
                update_application_status(job_id, "scraped", workflow_id=workflow_id)
                started_count += 1

        return {"status": f"Successfully ingested scraped jobs. Started {started_count} workflows."}
    except Exception as e:
        logger.error(f"Scraping trigger error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("src.main:app", host=config.API_HOST, port=config.API_PORT, reload=True)
