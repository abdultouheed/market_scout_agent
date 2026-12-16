# Talent Market Scout Agent — Project Write-up

## 1. Project overview

Talent Market Scout is an AI-powered agent designed to create a talent market brief for a specified job role and location. It retrieves recent job postings from the Adzuna Jobs API, analyses the information available in those postings, identifies commonly requested skills and calculates selected market statistics.

The application is built with LangGraph and presented through a Streamlit web interface. It also supports a human-in-the-loop process: when a user's hiring request is too vague, the agent pauses, asks clarification questions and continues after the user responds.

The goal is to turn a basic hiring-market query into a structured report that can help users understand job demand, skill requirements, salary disclosures and the general hiring outlook.

## 2. Problem statement

Understanding the talent market for a particular role can require reviewing many job advertisements from different employers. Manually comparing these postings takes time, and important information—such as frequently requested skills, salary ranges and hiring activity—may be spread across many descriptions.

Talent Market Scout Agent automates part of this research process by collecting relevant job postings and summarizing patterns from the retrieved data.

## 3. Objectives

- Accept a job role and location as input.
- Identify incomplete or vague requests and ask follow-up questions.
- Prepare a search plan with relevant job-title variations and keywords.
- Retrieve job postings through the Adzuna API.
- Remove duplicate and irrelevant results.
- Extract skills mentioned in job descriptions.
- Calculate useful statistics from the retrieved postings.
- Generate a structured market brief with confidence labels.
- Allow users to view and download the report.

## 4. Technologies used

| Technology | Purpose |
|---|---|
| Python | Main programming language and data processing |
| Streamlit | Web interface for user input and report display |
| LangGraph | Workflow orchestration, conditional routing and pause/resume |
| LangChain | LLM integration and tool calling |
| Pydantic | Structured schemas for model outputs |
| Adzuna Jobs API | Retrieval of job postings |
| Requests | HTTP requests to the jobs API |
| python-dotenv | Loading configuration from the `.env` file |
| JSON / Markdown | Report output formats |

## 5. System workflow

### Step 1: User request

The user enters:
- Job role
- Location
- Optional details, such as seniority, remote/on-site preference or currency

The Streamlit application sends this information to the LangGraph workflow.

### Step 2: Request clarity check

The `check_request` node uses an LLM and the `Clarity` Pydantic schema to decide whether the role and location are specific enough for a search.

If the request is unclear, the graph routes to `ask_user`. This node uses LangGraph's `interrupt()` function to pause execution and present up to three clarification questions. The user's answers are passed back through `Command(resume=answers)` so the same graph run can continue.

### Step 3: Search planning

The `plan` node uses the original request and any clarification answers to create a structured search plan.

The plan contains:
- Adzuna country code
- Search location
- Job-title variations
- Relevant title keywords
- Maximum posting age
- Assumptions made by the agent

The plan is represented by the `Plan` Pydantic model.

### Step 4: Job-posting retrieval

The `search_jobs` tool calls the Adzuna Jobs API. The `fetch` node asks the LLM to call this tool separately for each planned job-title variation.

The tool retrieves posting details such as:
- Job title
- Company
- Location
- Date created
- Salary minimum and maximum, when available
- Whether the salary is predicted
- Job description

The API request includes retry handling for rate limits, server errors and request failures.

### Step 5: Filtering, deduplication and search broadening

The agent combines newly retrieved postings with previously collected results. It removes duplicates using the job title, company and location, then keeps postings whose titles match the planned keywords.

The workflow checks whether it has collected at least 30 relevant postings. If not, it routes to `broaden`, which increments the search attempt. The next search uses more general job titles and a wider posting-age window. The graph allows up to two broadened retries before moving to analysis.

### Step 6: Job-posting analysis

The `analyse` node processes up to 500 postings. It divides them into batches of 100 and asks the LLM to extract up to eight skills from each posting using the `BatchResult` schema.

The code canonicalises selected skill aliases—for example, `postgres` becomes `postgresql` and `powerbi` becomes `power bi`—before counting how many postings mention each skill.

The node also calculates statistics in Python, including:
- Total relevant postings
- Median posting age
- Number of postings published in the last 14 days
- Top employers
- Number and percentage of postings with usable disclosed salaries
- Top skills and their posting counts
- Salary median and 25th–75th percentile values, when enough salary data is available

Predicted salary values are excluded from the salary calculations. Values below 500 are treated as hourly and annualised using 2,080 hours.

### Step 7: Brief generation

The `write_brief` node uses the computed statistics to generate the final report through the `Brief` Pydantic schema.

The report contains:
- A short market summary
- Key findings with supporting posting counts
- Confidence labels
- Recommended job title
- Salary band
- Skills to highlight
- Hiring outlook
- A short explanation of the outlook

Confidence labels are assigned in Python based on the number of postings supporting each insight:
- **High:** 30 or more postings
- **Medium:** 10–29 postings
- **Low:** Fewer than 10 postings

This makes the confidence rule consistent rather than relying on the LLM to choose the label.

### Step 8: Display and export

The Streamlit application displays the completed brief, key metrics and the LangGraph workflow. Users can download the result in JSON or Markdown format.

The agent module also includes a command-line interface that can save `brief.json` and `brief.md` files under the `samples/` directory.

## 6. LangGraph design

The workflow is implemented using a `StateGraph` with the following nodes:

| Node | Responsibility |
|---|---|
| `check_request` | Checks whether the user's request is clear |
| `ask_user` | Pauses and collects clarification answers |
| `plan` | Creates the job-search plan |
| `fetch` | Retrieves and filters job postings |
| `broaden` | Expands the search when there are too few results |
| `analyse` | Extracts skills and calculates statistics |
| `write_brief` | Generates the final market brief |

The graph uses conditional routing after `check_request` and `fetch`. It is compiled with LangGraph's `MemorySaver` checkpointer so that a paused workflow can resume on the same thread while the application is running.

## 7. Streamlit application

The Streamlit interface provides a simple way to interact with the agent.

The application:
1. Builds the graph once per browser session and stores it in `st.session_state`.
2. Collects the role, location and optional details through a form.
3. Creates a new thread ID for each new market-brief request.
4. Shows a spinner while the agent runs.
5. Displays clarification questions if the graph is interrupted.
6. Resumes the graph when the user submits answers.
7. Displays the final report and download buttons when processing is complete.

## 8. Key implementation decisions

**Structured LLM output:** Pydantic schemas define the expected format for clarity checks, search plans, skill extraction and final reports.

**Python-based numeric calculations:** Posting counts, skill counts, salary statistics and confidence thresholds are calculated in Python. The LLM is used to interpret and describe the computed information.

**Bounded search expansion:** The minimum-posting target and retry limit help the agent broaden a narrow search without retrying indefinitely.

**Human-in-the-loop interaction:** The graph can pause for clarification instead of making every assumption silently.

**Run notes and assumptions:** The final report records questions, answers, assumptions and workflow notes so that users can understand how the brief was produced.

## 9. Limitations

- The results depend on the postings available through Adzuna and the API's response.
- Some postings do not disclose salary information, so salary statistics may be unavailable or based on a limited subset.
- Job descriptions may be incomplete, repetitive or inconsistent.
- LLM-based skill extraction can miss skills or interpret descriptions incorrectly.
- The hiring outlook is a generated interpretation of the available statistics, not a prediction or guarantee.
- If fewer than 30 relevant postings are found after the retries, the report is based on limited data and should be interpreted cautiously.
- `MemorySaver` stores graph checkpoints in memory; it does not provide persistent storage across application restarts.

## 10. Possible future enhancements

- Integrate additional job-search APIs or trusted data sources.
- Add filters for experience level, work mode and employment type.
- Add charts for skill demand, salary distribution and posting activity.
- Save previous reports in a database and compare results over time.
- Add PDF and CSV report exports.
- Add automated tests for graph routing, API failures and output validation.
- Add more detailed source links for individual job postings, if supported by the data source.

## 11. Conclusion

Talent Market Scout demonstrates how an LLM can be combined with external API data and a stateful workflow to automate a practical research task. LangGraph manages the steps and conditional decisions, the Adzuna API supplies job-posting data, Python calculates the numerical statistics, and the LLM helps interpret and present the findings.

The result is a Streamlit-based agent that turns a role and location into a structured talent market brief, while supporting clarification, bounded search retries and downloadable reports.
