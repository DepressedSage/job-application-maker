from datetime import timedelta
from typing import Dict, Any
from temporalio import workflow

# import activities dynamically inside workflow namespace
with workflow.unsafe.imports_passed_through():
    from src.activities import (
        check_relevance,
        research_company,
        generate_cover_letter,
        fill_form_playwright,
        parse_resume_activity,
    )

@workflow.defn(name="ApplyJobWorkflow")
class ApplyJobWorkflow:
    def __init__(self) -> None:
        self.manual_intervention_required: bool = False
        self.approved_by_user: bool = False

    @workflow.signal
    def user_approve_submission(self, approved: bool) -> None:
        """
        Receives approval signals from the user dashboard.
        Triggers continuation of the workflow execution.
        """
        self.approved_by_user = approved
        self.manual_intervention_required = False

    @workflow.run
    async def run(self, job_id: int) -> Dict[str, str]:
        # Step 1: Evaluate job relevance against profile
        relevance = await workflow.execute_activity(
            check_relevance,
            job_id,
            schedule_to_close_timeout=timedelta(minutes=5)
        )
        
        if not relevance.is_relevant:
            return {"status": "skipped", "reason": relevance.match_reason}

        # Step 2: Run company profile web search and crawl
        await workflow.execute_activity(
            research_company,
            job_id,
            schedule_to_close_timeout=timedelta(minutes=10)
        )

        # Step 3: Generate tailored cover letter & answers
        await workflow.execute_activity(
            generate_cover_letter,
            job_id,
            schedule_to_close_timeout=timedelta(minutes=5)
        )

        # Step 4: Fill form with Playwright
        fill_result = await workflow.execute_activity(
            fill_form_playwright,
            job_id,
            schedule_to_close_timeout=timedelta(minutes=20)
        )

        # If it's a manual ATS or requires human review (CAPTCHA/Review screen)
        if fill_result.get("requires_review"):
            self.manual_intervention_required = True
            
            # Workflow pauses statefully, consuming no active resources, 
            # waiting for the user to signal approval via the web UI.
            await workflow.wait_condition(
                lambda: not self.manual_intervention_required
            )
            
            if not self.approved_by_user:
                return {"status": "cancelled_by_user"}

        return {"status": "applied"}

@workflow.defn(name="ParseResumeWorkflow")
class ParseResumeWorkflow:
    @workflow.run
    async def run(self, file_path: str) -> Dict[str, Any]:
        return await workflow.execute_activity(
            parse_resume_activity,
            file_path,
            schedule_to_close_timeout=timedelta(minutes=5)
        )
