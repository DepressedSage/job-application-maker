# Prompt templates for the LLM matching and personalization steps

RESUME_PARSING_PROMPT = """
You are a state-of-the-art resume parser. 
Analyze the raw resume text provided below and extract the candidate's professional profile details.
Output the parsed data strictly in JSON format conforming to the following schema:

{{
  "name": "Candidate's full name",
  "email": "Candidate's email address (validate structure)",
  "phone": "Candidate's phone number",
  "links": {{
    "linkedin": "LinkedIn profile URL (or empty string)",
    "github": "GitHub profile URL (or empty string)",
    "portfolio": "Personal website or portfolio URL (or empty string)"
  }},
  "skills": ["Skill 1", "Skill 2", ...],
  "experience": [
    {{
      "role": "Job Title / Role",
      "company": "Company Name",
      "duration": "Duration (e.g., Nov 2025 - Present)",
      "highlights": ["Key achievement 1 (quantify results if possible)", "Key achievement 2", ...]
    }}
  ]
}}

Guidelines:
1. Ensure the output is valid, raw JSON only. Do not wrap in markdown blocks like ```json ... ```.
2. Clean and standardize phone numbers.
3. Extract distinct, specific technical skills and programming languages into the flat `skills` list.
4. Keep experience highlights action-oriented, starting with strong past-tense verbs (e.g., "Led", "Designed", "Orchestrated", "Implemented").

Raw Resume Text:
{resume_text}
"""

RELEVANCE_SCREENING_PROMPT = """
You are an expert technical recruiter and alignment analyst.
Evaluate the candidate's profile against the job description based on the criteria below.

Candidate Target Criteria:
- Target Titles: {target_titles}
- Required Skills: {required_keywords}
- Preferred Skills: {preferred_keywords}
- Exclude Keywords: {excluded_keywords}
- Min Salary: {min_salary}

Candidate Resume Profile:
{candidate_profile}

Job Description details:
Title: {job_title}
Company: {company_name}
Location: {job_location}
Salary: {job_salary}
Description:
{job_description}

Guidelines for Scoring (0 to 100):
- 90-100: Perfect alignment. Meets all required and preferred keywords, matching job title or direct equivalent, CTC within range, location matches.
- 70-89: Good alignment. Meets all required keywords, but misses some preferred keywords or title is slightly different.
- 50-69: Weak alignment. Misses some required keywords or title is very different.
- <50: Poor alignment. Completely misaligned.

Deal-Breakers & Strict Rules:
1. If the job description contains any keyword listed in "Exclude Keywords", `is_relevant` MUST be false and `match_score` MUST be 0.
2. If the salary range is specified and is significantly below "Min Salary", reduce the score by at least 20 points.

Output the result strictly in this JSON format:
{{
  "match_score": 90,
  "is_relevant": true,
  "match_reason": "A professional summary explaining the alignment. Mention exactly which required/preferred keywords are matched, which are missing, and any title or salary alignment details."
}}

Ensure the output is valid, raw JSON only. Do not wrap in markdown blocks like ```json ... ```.
"""

COMPANY_RESEARCH_PROMPT = """
You are an expert corporate research analyst. 
Analyze the raw web search and scraped homepage results for the company "{company_name}".
Synthesize the findings and output them exactly matching this JSON schema:

{{
  "company_name": "{company_name}",
  "industry": "Primary industry or market sector",
  "description": "A concise 1-2 sentence description of the company's core operations",
  "key_products": ["Product or service 1", "Product or service 2", ...],
  "business_model": "How the company makes money (B2B SaaS, B2C E-commerce, Marketplace, etc.)",
  "tech_stack": ["Tech/Language 1", "Tech/Language 2", ...],
  "summary_paragraph": "A highly detailed, professional company summary paragraph highlighting their core value proposition and engineering domain, suitable for personalizing a cover letter."
}}

Ensure the output is valid, raw JSON only. Do not wrap in markdown blocks like ```json ... ```.

Raw Search Results:
{search_results}
"""

TAILORING_PROMPT = """
You are an expert career consultant.
Generate a highly personalized, compelling cover letter and tailored answers to the job-specific screening questions.

Candidate Resume Profile:
{candidate_profile}

Job Description:
Title: {job_title}
Company: {company_name}
Description:
{job_description}

Company Research Details (JSON format):
{company_summary}

List of Screening Questions:
{screening_questions}

Cover Letter Instructions (3 paragraphs maximum):
1. **Paragraph 1 (Intro):** Express enthusiasm for the specific role at {company_name}. Mention a key product, technology, or mission from the company research details that excites you.
2. **Paragraph 2 (Body):** Connect the candidate's core projects (e.g. distributed workflows using Temporal, or noVNC, FastAPI, Postgres) to the company's technical domain. Emphasize actual engineering outcomes, metrics, or challenges solved.
3. **Paragraph 3 (Outro):** State a confident call to action for an interview and sign off.

Writing Style Guidelines:
- **Do NOT use generic AI buzzwords or cliché openings** (e.g., "I am writing to express my enthusiastic interest...", "Thrilled to apply...", "In today's fast-paced digital world..."). Keep it natural, professional, and punchy.
- Ensure the tone is confident and technical.

Screening Questions Guidelines:
- Write 2-3 concise, high-impact sentences for each question.
- Always tie the answers directly to the candidate's real experience.

Output the result strictly in this JSON format:
{{
  "cover_letter": "Dear Hiring Manager,\\n\\n[Paragraph 1]\\n\\n[Paragraph 2]\\n\\n[Paragraph 3]\\n\\nSincerely,\\n[Candidate Name]",
  "q_and_a": [
    {{
      "question": "Question text...",
      "answer": "Tailored answer text..."
    }}
  ]
}}

Ensure the output is valid, raw JSON only. Do not wrap in markdown blocks like ```json ... ```.
"""
