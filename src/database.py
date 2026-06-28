import json
from typing import Any, Dict, Optional
import psycopg2
from psycopg2 import pool
from psycopg2.extras import RealDictCursor
from src.config import config
from src.models import ScrapedJobData

# Global connection pool initialized lazily
_pool: Optional[pool.SimpleConnectionPool] = None

def get_db_connection() -> Any:
    """
    Establishes and returns a connection from the PostgreSQL connection pool.
    """
    global _pool
    if _pool is None:
        # Initialize pool using connection parameters from environment config
        _pool = pool.SimpleConnectionPool(
            minconn=1,
            maxconn=20,
            dsn=config.DATABASE_URL
        )
    return _pool.getconn()

def release_db_connection(conn: Any) -> None:
    """
    Releases a connection back to the pool.
    """
    global _pool
    if _pool is not None and conn is not None:
        _pool.putconn(conn)

def init_db() -> None:
    """
    Initializes database tables by executing schema.sql contents if tables do not exist.
    """
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            # Read schema.sql from the project root
            with open("schema.sql", "r") as f:
                schema_sql = f.read()
            cur.execute(schema_sql)
        conn.commit()
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        release_db_connection(conn)

def save_scraped_job(job_data: ScrapedJobData) -> Optional[int]:
    """
    Inserts a scraped job record into the database, checking for duplicates.
    Returns the unique ID of the inserted job, or None if it already exists.
    """
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            # Verify if job URL is already parsed
            cur.execute("SELECT id FROM jobs WHERE job_url = %s", (str(job_data.job_url),))
            row = cur.fetchone()
            if row is not None:
                return None

            cur.execute(
                """
                INSERT INTO jobs (title, company_name, job_url, description, location, salary_range, experience_required, posted_date, source)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (
                    job_data.title,
                    job_data.company_name,
                    str(job_data.job_url),
                    job_data.description,
                    job_data.location,
                    job_data.salary_range,
                    job_data.experience_required,
                    job_data.posted_date,
                    job_data.source
                )
            )
            job_id: int = cur.fetchone()[0]
            conn.commit()
            return job_id
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        release_db_connection(conn)

def get_job(job_id: int) -> Dict[str, Any]:
    """
    Retrieves job details from the database.
    """
    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT * FROM jobs WHERE id = %s", (job_id,))
            row = cur.fetchone()
            if row is None:
                raise ValueError(f"Job with ID {job_id} not found.")
            return dict(row)
    finally:
        release_db_connection(conn)

def get_settings() -> Dict[str, Any]:
    """
    Retrieves the user's settings and resume criteria.
    If no settings row exists, it inserts a default configuration row and returns it.
    """
    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT * FROM settings LIMIT 1")
            row = cur.fetchone()
            if row is not None:
                return dict(row)

            # Insert default row
            cur.execute(
                """
                INSERT INTO settings (screening_model, tailoring_model)
                VALUES (%s, %s)
                RETURNING *
                """,
                (config.SCREENING_MODEL, config.TAILORING_MODEL)
            )
            new_row = cur.fetchone()
            conn.commit()
            return dict(new_row)
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        release_db_connection(conn)

def update_application_status(job_id: int, status: str, workflow_id: Optional[str] = None) -> bool:
    """
    Updates the pipeline state and timestamp for an application.
    If the application row doesn't exist, it creates it.
    """
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM applications WHERE job_id = %s", (job_id,))
            row = cur.fetchone()
            
            if row is None:
                cur.execute(
                    """
                    INSERT INTO applications (job_id, workflow_id, status)
                    VALUES (%s, %s, %s)
                    """,
                    (job_id, workflow_id, status)
                )
            else:
                if workflow_id:
                    cur.execute(
                        """
                        UPDATE applications 
                        SET status = %s, workflow_id = %s, updated_at = NOW()
                        WHERE job_id = %s
                        """,
                        (status, workflow_id, job_id)
                    )
                else:
                    cur.execute(
                        """
                        UPDATE applications 
                        SET status = %s, updated_at = NOW()
                        WHERE job_id = %s
                        """,
                        (status, job_id)
                    )
            conn.commit()
            return True
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        release_db_connection(conn)

def get_company_profile(company_name: str) -> Optional[Dict[str, Any]]:
    """
    Retrieves a cached company profile based on the company's name.
    """
    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT * FROM company_profiles WHERE company_name = %s", (company_name,))
            row = cur.fetchone()
            return dict(row) if row else None
    finally:
        release_db_connection(conn)

def save_company_profile(company_name: str, homepage_url: Optional[str], summary: str, scraped_content: Optional[str]) -> int:
    """
    Saves a company's research profile to cache.
    """
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO company_profiles (company_name, homepage_url, summary, scraped_content)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (company_name) DO UPDATE 
                SET homepage_url = EXCLUDED.homepage_url, summary = EXCLUDED.summary, scraped_content = EXCLUDED.scraped_content, updated_at = NOW()
                RETURNING id
                """,
                (company_name, homepage_url, summary, scraped_content)
            )
            profile_id: int = cur.fetchone()[0]
            conn.commit()
            return profile_id
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        release_db_connection(conn)

def link_company_profile_to_application(job_id: int, company_profile_id: int) -> bool:
    """
    Links a cached company profile record to an active application.
    """
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE applications 
                SET company_profile_id = %s, updated_at = NOW()
                WHERE job_id = %s
                """,
                (company_profile_id, job_id)
            )
            conn.commit()
            return True
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        release_db_connection(conn)

def save_relevance_result(job_id: int, match_score: int, match_reason: str) -> bool:
    """
    Saves job matching/screening evaluations to PostgreSQL.
    """
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE applications 
                SET match_score = %s, match_reason = %s, updated_at = NOW()
                WHERE job_id = %s
                """,
                (match_score, match_reason, job_id)
            )
            conn.commit()
            return True
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        release_db_connection(conn)

def save_tailored_assets(job_id: int, cover_letter: str, form_answers: Dict[str, Any]) -> bool:
    """
    Saves a tailored cover letter and custom question answers generated by LLMs to PostgreSQL.
    """
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE applications 
                SET cover_letter = %s, form_answers = %s, updated_at = NOW()
                WHERE job_id = %s
                """,
                (cover_letter, json.dumps(form_answers), job_id)
            )
            conn.commit()
            return True
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        release_db_connection(conn)

def get_application_details(job_id: int) -> Optional[Dict[str, Any]]:
    """
    Gets detailed information about a job application, including company profile cache.
    """
    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT a.*, cp.homepage_url, cp.summary as company_summary
                FROM applications a
                LEFT JOIN company_profiles cp ON a.company_profile_id = cp.id
                WHERE a.job_id = %s
                """,
                (job_id,)
            )
            row = cur.fetchone()
            return dict(row) if row else None
    finally:
        release_db_connection(conn)
