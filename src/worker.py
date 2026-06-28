import asyncio
import logging
from temporalio.client import Client
from temporalio.worker import Worker

from src.config import config
from src.database import init_db
from src.workflows import ApplyJobWorkflow, ParseResumeWorkflow, ScrapeJobsWorkflow
from src.activities import (
    check_relevance,
    research_company,
    generate_cover_letter,
    fill_form_playwright,
    parse_resume_activity,
    scrape_jobs_activity,
    finalize_application_activity,
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def main() -> None:
    # Initialize PostgreSQL tables
    logger.info("Initializing PostgreSQL database...")
    init_db()

    # Establish connection to the Temporal server
    logger.info(f"Connecting to Temporal server at: {config.TEMPORAL_URL}")
    client = await Client.connect(config.TEMPORAL_URL)

    # Register workflow and activities on the queue
    worker = Worker(
        client,
        task_queue="job-applier-task-queue",
        workflows=[ApplyJobWorkflow, ParseResumeWorkflow, ScrapeJobsWorkflow],
        activities=[
            check_relevance,
            research_company,
            generate_cover_letter,
            fill_form_playwright,
            parse_resume_activity,
            scrape_jobs_activity,
            finalize_application_activity,
        ],
    )

    logger.info("Temporal Worker initialized. Starting listening loop...")
    await worker.run()

if __name__ == "__main__":
    asyncio.run(main())
