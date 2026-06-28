from dataclasses import dataclass, field as dc_field
from pydantic import BaseModel, Field, EmailStr, HttpUrl
from datetime import datetime
from typing import List, Dict, Optional


# ---------------------------------------------------------------------------
# Temporal activity / workflow boundary types (plain dataclasses so the
# default Temporal data converter can serialize them without a custom codec)
# ---------------------------------------------------------------------------

@dataclass
class ApplyJobInput:
    job_id: int

@dataclass
class ApplyJobOutput:
    status: str          # "applied" | "skipped" | "cancelled_by_user" | "error"
    reason: Optional[str] = None

@dataclass
class ParseResumeInput:
    file_path: str

@dataclass
class ScrapeJobsOutput:
    job_ids: List[int]
    source: str
    triggered_count: int = 0

@dataclass
class CheckRelevanceInput:
    job_id: int
    workflow_id: str     # written to applications.workflow_id on first activity call

@dataclass
class CheckRelevanceOutput:
    match_score: int
    is_relevant: bool
    match_reason: str

@dataclass
class JobActivityInput:
    job_id: int          # shared input for research_company, generate_cover_letter, fill_form_playwright

@dataclass
class FillFormOutput:
    requires_review: bool
    vnc_port: Optional[int] = None

class ExperienceDetail(BaseModel):
    role: str = Field(..., description="Job Title")
    company: str = Field(..., description="Company name")
    duration: str = Field(..., description="Dates of employment")
    highlights: List[str] = Field(default_factory=list, description="Core achievements")

class ProfileData(BaseModel):
    name: str
    email: EmailStr
    phone: str
    links: Dict[str, str] = Field(default_factory=dict, description="URLs to LinkedIn, Github etc")
    skills: List[str] = Field(default_factory=list, description="Technical skills list")
    experience: List[ExperienceDetail] = Field(default_factory=list)

class ScrapedJobData(BaseModel):
    title: str
    company_name: str
    job_url: HttpUrl
    description: str
    location: str
    salary_range: Optional[str] = None
    experience_required: Optional[str] = None
    source: str
    posted_date: datetime

class RelevanceResult(BaseModel):
    match_score: int
    is_relevant: bool
    match_reason: str

class AnswerItem(BaseModel):
    question: str
    answer: str

class FormAnswers(BaseModel):
    q_and_a: List[AnswerItem]
