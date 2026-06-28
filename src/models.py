from pydantic import BaseModel, Field, EmailStr, HttpUrl
from datetime import datetime
from typing import List, Dict, Optional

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
