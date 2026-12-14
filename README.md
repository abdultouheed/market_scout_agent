# Talent Market Scout Agent

An AI-powered talent market research agent that gathers recent job postings for a role and location, analyses the skills and available salary information, and produces a structured talent market brief.

The project uses **LangGraph** to coordinate the workflow, an LLM for request clarification, search planning, skill extraction and report writing, and the **Adzuna Jobs API** to retrieve job postings. A Streamlit interface makes the agent accessible through a web UI.

## Features

- **Request understanding:** Checks whether the requested job role and location are specific enough to search.
- **Human-in-the-loop clarification:** Pauses and asks up to three targeted questions when the request is unclear. The workflow resumes with the user's answers.
- **LLM-generated search plan:** Creates job-title variants, keywords, a country code, a location and search assumptions.
- **Live job-posting retrieval:** Uses the Adzuna API to retrieve recent postings for each title variant.
- **Automatic search broadening:** If fewer than 30 relevant postings are found, the agent broadens the search and retries up to two times.
- **Deduplication and relevance filtering:** Removes duplicate postings and filters results using planned title keywords.
- **Batch skill extraction:** Uses the LLM to identify skills mentioned in job descriptions, processing postings in batches.
- **Market statistics:** Calculates posting age, recent posting counts, leading employers, top skills and salary statistics from retrieved data.
- **Confidence labels:** Assigns High, Medium or Low confidence to insights based on the number of postings supporting them.
- **Downloadable report:** Displays the brief in Streamlit and provides JSON and Markdown downloads.
- **Workflow visibility:** Displays the LangGraph workflow when the report is ready.

## Tech stack

- Python
- Streamlit
- LangGraph
- LangChain
- Pydantic
- Adzuna Jobs API
- Requests
- python-dotenv
- LLM provider configured through LangChain's `init_chat_model`

## Project structure

```text
market_scout_agent/
│
├── new_env/             # Python virtual environment (do not commit)
├── samples/             # Sample or generated output files
├── .gitignore
├── .env.example         # Template for required environment variables
├── agent.py             # Agent logic, tools, state, graph and report formatter
├── app.py               # Streamlit web application
├── requirements.txt     # Python dependencies
├── README.md             # Project documentation
└── writeup.md            # Detailed project explanation
```

> **Important:** The Streamlit code imports `build_graph` and `to_markdown` from `agent.py`. Make sure the file is named `agent.py` (not `agetn.py`) and is in the same project directory as `app.py`.

## How the workflow works

```text
User enters role, location and optional details
                    |
                    v
             Check the request
                    |
          Is the request clear?
             /           \
           No             Yes
           |               |
           v               |
       Ask questions       |
           |               |
           +-------+-------+
                   |
                   v
            Create search plan
                   |
                   v
       Search Adzuna for title variants
                   |
                   v
        Deduplicate and filter postings
                   |
                   v
        Are there at least 30 postings?
              /           \
            No             Yes
            |               |
            v               |
       Broaden search       |
       (up to 2 retries)    |
            |               |
            +-------+-------+
                    |
                    v
          Analyse job postings
          - Extract skills in batches
          - Calculate market statistics
                    |
                    v
          Generate talent market brief
                    |
                    v
          Display and download report
```

## Getting started

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd market_scout_agent
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv new_env
.\new_env\Scripts\Activate.ps1
```

Windows Command Prompt:

```cmd
python -m venv new_env
new_env\Scripts\activate
```

macOS / Linux:

```bash
python -m venv new_env
source new_env/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root using `.env.example` as a template.

The agent reads these variables:

```env
# Adzuna API credentials
ADZUNA_APP_ID=your_adzuna_app_id
ADZUNA_APP_KEY=your_adzuna_app_key

# LLM configuration
MODEL=google_genai:gemini-3.5-flash-lite
GOOGLE_API_KEY=your_google_api_key
```

The default model shown above uses Google's Gemini integration. If you configure a different LangChain-supported model, set `MODEL` and the corresponding provider API key according to that provider's requirements.

Get Adzuna API credentials from the Adzuna developer portal. Keep real API keys in `.env`; never commit `.env` or publish credentials in source code.

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

Streamlit will display a local URL in the terminal. Open it in your browser.

## Using the application

1. Enter a job role, such as `Data Analyst`.
2. Enter a location, such as `Bangalore`.
3. Optionally provide details such as experience level, remote or on-site preference, or currency.
4. Select **Generate market brief**.
5. If the request is unclear, answer the agent's clarification questions and select **Continue**.
6. Review the generated market brief and its statistics.
7. Download the report as JSON or Markdown if required.

## How the analysis is handled

- The agent aims to collect at least **30 relevant postings** before analysis. If it cannot, it broadens the search up to **two times** and records the limitation in the run notes.
- Each Adzuna search requests up to 50 results per page, with up to three pages per search call.
- The analysis is capped at **500 postings**.
- Skill extraction is performed in batches of **100 postings**.
- Salary calculations use only disclosed salaries that are not marked as predicted by Adzuna. Values below 500 are treated as hourly and annualised using 2,080 hours.
- A salary median and 25th–75th percentile range are calculated only when at least four usable salary values are available.
- Insight confidence is based on the number of postings supporting the finding: High (30 or more), Medium (10–29), and Low (fewer than 10).

These are implementation rules, not guarantees that every search will return enough postings or salary data. Results depend on API availability, the selected location, the search terms and the source postings.

## Output

The Streamlit app provides:

- A summary of the market
- Evidence-backed insights with confidence labels
- Recommended job title, salary band and skills to highlight
- Hiring outlook and its reason
- Run notes, assumptions and any clarification questions
- Download buttons for `brief.json` and `brief.md`

The CLI workflow in `agent.py` can also save reports under `samples/`:

```bash
python agent.py "Data Analyst" "Bangalore"
```

Optional arguments:

```bash
python agent.py "Data Analyst" "Bangalore" --details "Entry level, on-site"
python agent.py "Data Analyst" "Bangalore" --out "samples/data_analyst_bangalore"
```

The CLI asks clarification questions in the terminal if the graph pauses.

## Important notes and limitations

- The report reflects the postings retrieved from Adzuna at the time of the run; it is not a complete census of the job market.
- Job titles, descriptions, locations and salary disclosures can be inconsistent or incomplete.
- Salary statistics are based only on eligible disclosed salary values. They may not represent the full market.
- Skill extraction and narrative insights depend partly on LLM output. The project uses structured Pydantic schemas and computes key numeric statistics in Python to reduce unsupported numerical claims.
- The hiring outlook is an LLM-generated classification based on the computed statistics and the project's prompt guidance. Treat it as an analytical indicator, not a guarantee.
- The graph uses LangGraph's in-memory `MemorySaver` checkpointer. A paused run is intended to resume within the same running application session; it is not durable storage across server restarts.
- API credentials and provider usage may be subject to rate limits, quotas and costs.

## Future improvements

- Add more job-posting data sources.
- Add filters for experience, employment type and remote work.
- Store historical runs to compare market changes over time.
- Add charts for salary ranges, skill demand and posting trends.
- Add export options such as PDF and CSV.
- Add automated tests and stronger validation for API and LLM responses.

## License

Add a license file before distributing this project publicly. Until then, no open-source license is specified.
