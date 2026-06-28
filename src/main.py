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
from src.models import ProfileData, ScrapedJobData, ParseResumeInput
from src.workflows import ApplyJobWorkflow, ParseResumeWorkflow, ScrapeJobsWorkflow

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

@app.post("/upload-resume")
async def upload_resume(file: UploadFile = File(...)) -> ProfileData:
    """
    Receives various resume document files, untracks/saves them locally, and triggers the
    ParseResumeWorkflow via Temporal for robust orchestration and retries.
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

        # Start ParseResumeWorkflow and await its result.
        # Using execute_workflow (which is start + wait) is acceptable here
        # because resume parsing is synchronous from the user's perspective
        # and the timeout is short (5 min start_to_close on the activity).
        client = await get_temporal_client()
        workflow_id = f"parse-resume-workflow-{int(os.path.getmtime(file_path))}"

        profile_dict = await client.execute_workflow(
            ParseResumeWorkflow.run,
            ParseResumeInput(file_path=file_path),
            id=workflow_id,
            task_queue="job-applier-task-queue",
        )

        # Convert the dictionary return value back into ProfileData model
        profile = ProfileData.model_validate(profile_dict)
        return profile
    except Exception as e:
        logger.error(f"Error parsing resume PDF via Temporal: {e}")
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

        # Send approval signal — the workflow owns the final "applied" DB write.
        # Do NOT update the DB here: the workflow may still fail after receiving
        # the signal, which would leave the DB showing "applied" incorrectly.
        client = await get_temporal_client()
        handle = client.get_workflow_handle(workflow_id)
        await handle.signal(ApplyJobWorkflow.user_approve_submission, True)
        return {"status": "approval signal sent"}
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
            # Send skip signal — the workflow owns the final "skipped" DB write.
            client = await get_temporal_client()
            handle = client.get_workflow_handle(workflow_id)
            await handle.signal(ApplyJobWorkflow.user_approve_submission, False)
        return {"status": "skip signal sent"}
    except Exception as e:
        logger.error(f"Error signaling skip for job {job_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        release_db_connection(conn)

@app.post("/scrape/trigger")
async def trigger_scrape() -> Dict[str, str]:
    """
    Triggers the scraping workflow statefully via Temporal.
    This offloads long-running scraper network calls and child workflow dispatches
    to the Temporal orchestration system.
    """
    try:
        import time
        client = await get_temporal_client()
        workflow_id = f"scrape-jobs-workflow-{int(time.time())}"
        
        # Start ScrapeJobsWorkflow asynchronously and return immediately to the frontend
        await client.start_workflow(
            ScrapeJobsWorkflow.run,
            id=workflow_id,
            task_queue="job-applier-task-queue",
        )
        return {"status": "Scraping workflow triggered successfully."}
    except Exception as e:
        logger.error(f"Failed to trigger scraping workflow via Temporal: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("src.main:app", host=config.API_HOST, port=config.API_PORT, reload=True)
