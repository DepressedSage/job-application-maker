from datetime import timedelta
from typing import Optional
from temporalio import workflow

with workflow.unsafe.imports_passed_through():
    from src.activities import (
        check_relevance,
        research_company,
        generate_cover_letter,
        fill_form_playwright,
        parse_resume_activity,
        scrape_jobs_activity,
        finalize_application_activity,
    )
    from src.models import (
        ApplyJobInput, ApplyJobOutput,
        ParseResumeInput,
        ScrapeJobsOutput,
        CheckRelevanceInput,
        JobActivityInput,
    )


@workflow.defn(name="ApplyJobWorkflow")
class ApplyJobWorkflow:
    def __init__(self) -> None:
        self.manual_intervention_required: bool = False
        self.approved_by_user: bool = False

    @workflow.signal
    def user_approve_submission(self, approved: bool) -> None:
        """
        Receives approval or skip signals from the user dashboard.
        Triggers continuation of the workflow execution.
        """
        self.approved_by_user = approved
        self.manual_intervention_required = False

    @workflow.run
    async def run(self, inp: ApplyJobInput) -> ApplyJobOutput:
        try:
            # Step 1: Evaluate job relevance against profile.
            # Passes workflow_id so check_relevance can write it to the
            # applications table immediately, making the handle resolvable
            # for approve/skip signals from the FastAPI layer.
            relevance = await workflow.execute_activity(
                check_relevance,
                CheckRelevanceInput(
                    job_id=inp.job_id,
                    workflow_id=workflow.info().workflow_id,
                ),
                schedule_to_close_timeout=timedelta(days=1),
                start_to_close_timeout=timedelta(minutes=5),
            )

            if not relevance.is_relevant:
                await workflow.execute_activity(
                    finalize_application_activity,
                    inp.job_id, "skipped",
                    schedule_to_close_timeout=timedelta(minutes=1),
                    start_to_close_timeout=timedelta(seconds=30),
                )
                return ApplyJobOutput(status="skipped", reason=relevance.match_reason)

            # Step 2: Run company profile web search and crawl
            await workflow.execute_activity(
                research_company,
                JobActivityInput(job_id=inp.job_id),
                schedule_to_close_timeout=timedelta(days=1),
                start_to_close_timeout=timedelta(minutes=10),
            )

            # Step 3: Generate tailored cover letter & answers
            await workflow.execute_activity(
                generate_cover_letter,
                JobActivityInput(job_id=inp.job_id),
                schedule_to_close_timeout=timedelta(days=1),
                start_to_close_timeout=timedelta(minutes=5),
            )

            # Step 4: Fill form with Playwright (long-running; heartbeated)
            fill_result = await workflow.execute_activity(
                fill_form_playwright,
                JobActivityInput(job_id=inp.job_id),
                schedule_to_close_timeout=timedelta(days=7),
                start_to_close_timeout=timedelta(minutes=30),
                heartbeat_timeout=timedelta(seconds=30),
            )

            # Step 5: If manual ATS or CAPTCHA review is required, pause here.
            # The workflow suspends statefully (zero active resources) until the
            # user sends an approval or skip signal via the web UI.
            if fill_result.requires_review:
                self.manual_intervention_required = True
                await workflow.wait_condition(
                    lambda: not self.manual_intervention_required
                )
                if not self.approved_by_user:
                    await workflow.execute_activity(
                        finalize_application_activity,
                        inp.job_id, "skipped",
                        schedule_to_close_timeout=timedelta(minutes=1),
                        start_to_close_timeout=timedelta(seconds=30),
                    )
                    return ApplyJobOutput(status="cancelled_by_user")

            await workflow.execute_activity(
                finalize_application_activity,
                inp.job_id, "applied",
                schedule_to_close_timeout=timedelta(minutes=1),
                start_to_close_timeout=timedelta(seconds=30),
            )
            return ApplyJobOutput(status="applied")

        except Exception as e:
            workflow.logger.error(
                f"Unhandled error in ApplyJobWorkflow for job {inp.job_id}: {e}"
            )
            await workflow.execute_activity(
                finalize_application_activity,
                inp.job_id, "failed",
                schedule_to_close_timeout=timedelta(minutes=1),
                start_to_close_timeout=timedelta(seconds=30),
            )
            return ApplyJobOutput(status="error", reason=str(e))


@workflow.defn(name="ParseResumeWorkflow")
class ParseResumeWorkflow:
    @workflow.run
    async def run(self, inp: ParseResumeInput) -> dict:
        return await workflow.execute_activity(
            parse_resume_activity,
            inp,
            schedule_to_close_timeout=timedelta(days=1),
            start_to_close_timeout=timedelta(minutes=5),
        )


@workflow.defn(name="ScrapeJobsWorkflow")
class ScrapeJobsWorkflow:
    @workflow.run
    async def run(self) -> ScrapeJobsOutput:
        # Step 1: Run scraping activity to ingest new jobs (heartbeated)
        result = await workflow.execute_activity(
            scrape_jobs_activity,
            schedule_to_close_timeout=timedelta(days=7),
            start_to_close_timeout=timedelta(minutes=20),
            heartbeat_timeout=timedelta(seconds=30),
        )

        # Step 2: Kick off ApplyJobWorkflow for each ingested job ID as a child workflow
        for job_id in result.job_ids:
            await workflow.start_child_workflow(
                ApplyJobWorkflow.run,
                ApplyJobInput(job_id=job_id),
                id=f"apply-job-workflow-{job_id}",
                task_queue="job-applier-task-queue",
            )

        return ScrapeJobsOutput(
            job_ids=result.job_ids,
            source=result.source,
            triggered_count=len(result.job_ids),
        )
