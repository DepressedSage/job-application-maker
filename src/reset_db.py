import psycopg2
from src.config import config

def reset_database() -> None:
    """
    Drops all active tables (applications, jobs, company_profiles, settings)
    and re-runs schema.sql to reconstruct a clean database state.
    """
    print(f"Connecting to database at: {config.DATABASE_URL}...")
    try:
        conn = psycopg2.connect(config.DATABASE_URL)
    except Exception as e:
        print(f"Failed to connect to database: {e}")
        return

    try:
        with conn.cursor() as cur:
            print("Dropping existing tables with CASCADE...")
            cur.execute("DROP TABLE IF EXISTS applications CASCADE;")
            cur.execute("DROP TABLE IF EXISTS jobs CASCADE;")
            cur.execute("DROP TABLE IF EXISTS company_profiles CASCADE;")
            cur.execute("DROP TABLE IF EXISTS settings CASCADE;")
            
            print("Executing schema.sql to re-create clean tables...")
            with open("schema.sql", "r") as f:
                schema_sql = f.read()
            cur.execute(schema_sql)
        conn.commit()
        print("Database schema has been successfully re-created!")
    except Exception as e:
        conn.rollback()
        print(f"Error resetting database: {e}")
    finally:
        conn.close()

if __name__ == "__main__":
    reset_database()
