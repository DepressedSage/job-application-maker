# Job Applier Platform: Master Setup & Execution Manual

A containerized, Temporal-orchestrated, strictly-typed AI agent designed to scrape job boards, evaluate relevance using Gemini, perform company web research using local crawlers (DuckDuckGo + Crawl4AI), draft hyper-personalized cover letters/answers using a local Phi-4 LLM, auto-fill forms with Playwright, and pause for manual human confirmation and VNC submissions.

---

## 1. System Architecture & Topology

```mermaid
graph TD
    User["User Web Browser"]
    
    subgraph Docker_Compose_Environment["Docker Compose Environment"]
        App["FastAPI Dashboard (Port 8000)"]
        noVNC["noVNC Web client (Port 8083)"]
        Playwright["Playwright (Headed Browser via Xvfb :99)"]
        TemporalUI["Temporal UI (Port 8080)"]
        TemporalServer["Temporal Server (Port 7233)"]
        Postgres["PostgreSQL Database (Port 5432)"]
        LiteLLM["LiteLLM Proxy Server (Port 4000)"]
        Ollama["Ollama GPU Container (Port 11434)"]
    end
    
    User -->|Access Dashboard| App
    User -->|View & Control Browser| noVNC
    User -->|Monitor Workflows| TemporalUI
    
    App -->|Read/Write Jobs & States| Postgres
    App -->|Spawn Workflows & Send Signals| TemporalServer
    App -->|Automate browser| Playwright
    App -->|OpenAI SDK Calls| LiteLLM
    
    noVNC -->|Stream Browser Display| Playwright
    LiteLLM -->|Route Local Prompts| Ollama
    LiteLLM -.->|Route Remote API Prompts| OnlineLLMs[("Groq & Gemini APIs")]
    
    TemporalServer -->|Persist Orchestration State| Postgres
    Playwright -->|Write Application Results| Postgres
    Playwright -.->|Scrape & Apply| External[("External Job Portals")]
```

---

## 2. In-Depth Workflow Pipeline

The lifecycle of an application follows a strictly structured execution flow:

```mermaid
flowchart TD
    A[1. Scraper Ingestion] -->|Save jobs to DB| B(2. Workflow Launched)
    B --> C{3. Relevance Check}
    C -->|< 75 Match Score| D[Status: skipped]
    C -->|>= 75 Match Score| E[4. Company Profiling]
    E -->|ddgs research + Crawl4AI| F[5. Asset Tailoring]
    F -->|Generate Cover Letter & Q&A| G[6. Playwright Form Filling]
    G -->|Autocompletes text fields| H[7. Workflow Suspends]
    H -->|Ready for Review notification| I{8. Manual VNC Submission}
    I -->|User Approves| J[Status: applied]
    I -->|User Skips| K[Status: skipped]
```

### Detailed Operational Phases:
1. **Resume Processing:** When you upload `Adit-Sharma-updated.pdf`, it is parsed locally via `pypdf`. The text is analyzed using `gemini-flash` via LiteLLM to extract structure (skills, roles, history) and saved to database `settings`.
2. **Ingestion & Scraping:** When you trigger the scraper, the platform checks your target settings. If you select only `naukri`, it boots `epic-scrapers/naukri-scraper` (highly optimized and costing only **$1 / 1,000 jobs**). If multiple portals are chosen, it launches `webscrap18/job-scraper`.
3. **Relevance Evaluator:** Compiles a prompt containing your parsed resume, keywords, and job description, then queries the LLM for a match score (0-100) and reasoning. If the score falls below your threshold (default 75), the workflow stops.
4. **Company Research:** Executes a free DuckDuckGo search using `ddgs` for the company, then converts its website content into clean Markdown using the `Crawl4AI` scraping utility.
5. **Asset Tailoring:** Merges the job specifications, company summaries, and your resume profile to draft a targeted cover letter and custom question answers using a local **Phi-4 (14B)** model on your GPU.
6. **Autocompletion & Human-in-the-Loop VNC:** Playwright launches headed inside the container (using `Xvfb` display server), navigates to the job listing, and autofills the form fields. If submission or login is needed, it enters a wait state. The VNC server streams the display to your dashboard where you can log in, solve CAPTCHAs, and submit.

---

## 3. How to Start the Platform

### Prerequisites
1. **NVIDIA Container Toolkit:** If you have an NVIDIA GPU (e.g. 3070 Ti) and want local models to run fast, ensure the toolkit is configured on your Linux host:
   ```bash
   sudo apt-get install -y nvidia-container-toolkit
   sudo systemctl restart docker
   ```
2. **Docker & Compose:** Make sure Docker is running.

---

### Step-by-Step Launch

#### 1. Setup the Environment file
Copy the example configuration to `.env` in the root project folder:
```bash
cp .env.example .env
```
Open `.env` and fill in your keys:
*   `GEMINI_API_KEY`: Required if you use Google's Flash API for screening.
*   `APIFY_TOKEN`: Required for live job scraping crawls.
*   *Note: If you run 100% locally using Phi-4 for both screening and tailoring, you can leave API keys empty.*

#### 2. Re-create the Database Schema (If resetting)
If you are starting for the first time or modified schemas, run the reset utility:
```bash
python -m src.reset_db
```

#### 3. Compile and Boot the Containers
Build and run the stack in the background:
```bash
docker compose up --build -d
```
Verify all containers are up:
```bash
docker compose ps
```

#### 4. Load the Local LLM (Phi-4)
Ollama runs inside a container. Run this command to download the Microsoft Phi-4 model (requires ~7.5GB VRAM):
```bash
docker compose exec ollama ollama run phi4
```

---

## 4. Port Mappings & Services

*   **FastAPI Dashboard:** [http://localhost:8000](http://localhost:8000) (Upload resumes, view settings, manage job queues).
*   **noVNC Browser Client:** [http://localhost:8083](http://localhost:8083) (Interact with the live headed automated Playwright browser).
*   **Temporal Web Console:** [http://localhost:8080](http://localhost:8080) (Inspect background workflow execution paths and states).
*   **LiteLLM Admin Console:** [http://localhost:4000](http://localhost:4000) (Check LLM call rates, router logs, and latency).
