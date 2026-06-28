import os

class AppConfig:
    def __init__(self) -> None:
        self.DATABASE_URL: str = os.getenv(
            "DATABASE_URL", 
            "postgresql://adit:password123@db:5432/job_applier"
        )
        self.TEMPORAL_URL: str = os.getenv(
            "TEMPORAL_URL", 
            "temporal:7233"
        )
        self.OPENAI_BASE_URL: str = os.getenv(
            "OPENAI_BASE_URL", 
            "http://litellm:4000/v1"
        )
        self.APIFY_TOKEN: str = os.getenv(
            "APIFY_TOKEN", 
            ""
        )
        self.SCREENING_MODEL: str = os.getenv(
            "SCREENING_MODEL", 
            "gemini-flash"
        )
        self.TAILORING_MODEL: str = os.getenv(
            "TAILORING_MODEL", 
            "phi-4"
        )
        self.API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
        self.API_PORT: int = int(os.getenv("API_PORT", "8000"))

# Instantiate a single global config object
config: AppConfig = AppConfig()
