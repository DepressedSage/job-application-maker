-- User Settings & Resume Configuration
CREATE TABLE IF NOT EXISTS settings (
    id SERIAL PRIMARY KEY,
    resume_path VARCHAR(512),
    parsed_skills TEXT[],
    target_titles TEXT[],
    required_keywords TEXT[],
    preferred_keywords TEXT[],
    excluded_keywords TEXT[],
    min_salary INT,
    match_threshold INT DEFAULT 75,
    location_filters VARCHAR(255),
    experience_level VARCHAR(50),
    target_portals VARCHAR(50)[],
    screening_model VARCHAR(100) DEFAULT 'gemini-flash',
    tailoring_model VARCHAR(100) DEFAULT 'phi-4',
    webhook_url VARCHAR(512),
    max_jobs_to_scrape INT DEFAULT 10,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Cached Company Profiles to prevent search engine rate limits
CREATE TABLE IF NOT EXISTS company_profiles (
    id SERIAL PRIMARY KEY,
    company_name VARCHAR(255) UNIQUE NOT NULL,
    homepage_url VARCHAR(512),
    summary TEXT,
    scraped_content TEXT,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Scraped Job Listings
CREATE TABLE IF NOT EXISTS jobs (
    id SERIAL PRIMARY KEY,
    title VARCHAR(255) NOT NULL,
    company_name VARCHAR(255) NOT NULL,
    job_url TEXT UNIQUE NOT NULL,
    description TEXT,
    location VARCHAR(255),
    salary_range VARCHAR(100),
    experience_required VARCHAR(100),
    posted_date TIMESTAMP,
    source VARCHAR(50),
    scraped_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Applications and Temporal Execution State
CREATE TABLE IF NOT EXISTS applications (
    id SERIAL PRIMARY KEY,
    job_id INTEGER REFERENCES jobs(id) ON DELETE CASCADE,
    company_profile_id INTEGER REFERENCES company_profiles(id) ON DELETE SET NULL,
    workflow_id VARCHAR(255) UNIQUE,
    status VARCHAR(50) DEFAULT 'scraped', -- 'scraped', 'evaluating', 'skipped', 'ready_for_review', 'applied', 'failed'
    match_score INT,
    match_reason TEXT,
    cover_letter TEXT,
    form_answers JSONB,
    applied_at TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Optimization Indexes
CREATE INDEX IF NOT EXISTS idx_jobs_url ON jobs(job_url);
CREATE INDEX IF NOT EXISTS idx_applications_status ON applications(status);
CREATE INDEX IF NOT EXISTS idx_applications_workflow ON applications(workflow_id);
CREATE INDEX IF NOT EXISTS idx_company_profiles_name ON company_profiles(company_name);
