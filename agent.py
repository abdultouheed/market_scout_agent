import argparse
import json
import operator
import os
import re
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Annotated, Literal, TypedDict

import requests
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

load_dotenv()

# ---------------------------------------------------------------- settings
MIN_POSTINGS = 30      # fewer relevant postings than this -> broaden the search
MAX_RETRIES = 2        # at most 2 broadened searches
BATCH_SIZE = 100       # postings per LLM analysis call
MAX_ANALYSE = 500      # safety cap on postings analysed
HIGH, MEDIUM = 30, 10  # confidence thresholds (number of postings behind an insight)

CURRENCY = {"in": "INR", "us": "USD", "gb": "GBP", "ca": "CAD", "au": "AUD", "de": "EUR",
            "fr": "EUR", "nl": "EUR", "sg": "SGD", "za": "ZAR", "nz": "NZD"}
ALIASES = {"postgres": "postgresql", "js": "javascript", "ms excel": "excel",
           "microsoft excel": "excel", "power-bi": "power bi", "powerbi": "power bi"}

llm = init_chat_model(os.getenv("MODEL", "google_genai:gemini-3.5-flash-lite"))


# ---------------------------------------------------------------- state
class State(TypedDict, total=False):
    request: dict                          # {"role", "location", "details"} from the user
    questions: list[str]                   # clarifying questions (empty = request was clear)
    answers: list[str]                     # the user's answers after the pause
    plan: dict                             # search plan (titles, country, dates, assumptions)
    postings: list[dict]                   # deduplicated, relevant postings
    attempt: int                           # how many times we broadened the search
    notes: Annotated[list[str], operator.add]  # run notes, appended by every node
    final: dict                            # finished brief + run notes


# ---------------------------------------------------------------- output schemas (Pydantic)
class Clarity(BaseModel):
    is_clear: bool = Field(description="True if role and location are specific enough to search")
    questions: list[str] = Field(default=[], description="1-3 targeted questions if not clear")


class Plan(BaseModel):
    country: str = Field(description="Adzuna country code: in, us, gb, ca, au, de, fr, nl, sg, za, nz ...")
    location: str = Field(description="Location text to search, e.g. 'Bangalore'")
    title_variants: list[str] = Field(description="2-4 job title variants to search")
    keywords: list[str] = Field(description="lowercase words; a posting title must contain one to be relevant")
    max_days_old: int = 30
    assumptions: list[str] = Field(default=[], description="Assumptions made for vague input")


class PostingSkills(BaseModel):
    index: int
    skills: list[str]


class BatchResult(BaseModel):
    postings: list[PostingSkills]


class Insight(BaseModel):
    finding: str
    postings_behind: int = Field(description="Number of postings the finding is based on, taken from the stats")
    confidence: Literal["High", "Medium", "Low"] = "Low"  # overwritten in code from postings_behind


class Recommendations(BaseModel):
    job_title: str
    salary_band: str
    top_skills: list[str]


class Brief(BaseModel):
    summary: str = Field(description="2-3 sentences on the market for this role and location")
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str = Field(description="One-line reason")


def ask(schema, prompt, tries=3):
    """Call the LLM with structured output; retry if the output is malformed."""
    last = None
    for _ in range(tries):
        try:
            return llm.with_structured_output(schema).invoke(prompt)
        except Exception as e:  # malformed output / transient API error
            last = e
            time.sleep(1)
    raise last


# ---------------------------------------------------------------- the jobs API tool
@tool
def search_jobs(what: str, where: str, country: str = "us", max_days_old: int = 30, pages: int = 2) -> dict:
    """Search real job postings on Adzuna.
    what: job title to search. where: city/state. country: 2-letter Adzuna code (in, us, gb...).
    max_days_old: only postings newer than this. pages: pages of 50 results (1-3)."""
    out, error = [], None
    for page in range(1, min(pages, 3) + 1):
        url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
        params = {"app_id": os.getenv("ADZUNA_APP_ID"), "app_key": os.getenv("ADZUNA_APP_KEY"),
                  "what": what, "where": where, "max_days_old": max_days_old, "results_per_page": 50}
        data = None
        for attempt in range(3):  # retry on rate limit / timeout / server error
            try:
                r = requests.get(url, params=params, timeout=15)
                if r.status_code == 429 or r.status_code >= 500:
                    raise requests.RequestException(f"HTTP {r.status_code}")
                r.raise_for_status()
                data = r.json()
                break
            except (requests.RequestException, ValueError) as e:
                error = f"{type(e).__name__}: {e}"
                time.sleep(2 ** attempt)
        if data is None:
            break  # give up on this search, keep what we already have
        for j in data.get("results", []):
            out.append({"title": j.get("title", ""), "company": (j.get("company") or {}).get("display_name", ""),
                        "location": (j.get("location") or {}).get("display_name", ""),
                        "created": j.get("created", ""), "salary_min": j.get("salary_min"),
                        "salary_max": j.get("salary_max"), "salary_predicted": j.get("salary_is_predicted") == "1",
                        "description": j.get("description", "")})
        if len(data.get("results", [])) < 50:
            break
    return {"postings": out, "error": error}


# ---------------------------------------------------------------- nodes
def check_request(state: State):
    c = ask(Clarity, f"A user wants a talent market brief.\nRequest: {state['request']}\n"
                     "Is the role and location specific enough to search job postings? "
                     "('Engineer' is vague; 'Texas' is fine if the role is clear.) "
                     "If not, write 1-3 short, targeted questions.")
    return {"questions": [] if c.is_clear else c.questions[:3]}


def route_after_check(state: State):
    return "ask_user" if state["questions"] else "plan"


def ask_user(state: State):
    # Pauses the graph. Resumes here with Command(resume=answers); the value returned is the answers.
    answers = interrupt({"questions": state["questions"]})
    return {"answers": answers}


def plan(state: State):
    p = ask(Plan, f"Create a job search plan.\nRequest: {state['request']}\n"
                  f"Clarifying questions: {state.get('questions', [])}\nUser answers: {state.get('answers', [])}\n"
                  "If the input or answers are vague, pick the most common interpretation and list it under assumptions.")
    return {"plan": p.model_dump(), "notes": [f"Search plan: {p.title_variants} in {p.location} ({p.country})"]}


def fetch(state: State):
    """The model decides how to call the search_jobs tool (which titles, how many days, etc.)."""
    attempt, p = state.get("attempt", 0), state["plan"]
    extra = "" if attempt == 0 else (f" This is a BROADER retry: use more general titles, drop seniority words, "
                                     f"and set max_days_old={60 if attempt == 1 else 90}.")
    msg = llm.bind_tools([search_jobs]).invoke(
        f"Gather job postings for this plan: {p}.\nYou MUST call search_jobs separately for EVERY title variant (all of them, in one response) "
        f"(country='{p['country']}', where='{p['location']}').{extra}")
    found, notes = [], []
    for call in msg.tool_calls:
        res = search_jobs.invoke(call["args"])
        found += res["postings"]
        if res["error"]:
            notes.append(f"Jobs API problem for '{call['args'].get('what')}': {res['error']}")
    # merge with earlier attempts, remove duplicates, keep only relevant titles
    keywords = [k.lower() for k in p["keywords"]]
    seen, merged = set(), []
    for j in state.get("postings", []) + found:
        key = (j["title"].lower(), j["company"].lower(), j["location"].lower())
        relevant = not keywords or any(k in j["title"].lower() for k in keywords)
        if key not in seen and relevant:
            seen.add(key)
            merged.append(j)
    notes.append(f"Fetch attempt {attempt + 1}: {len(found)} raw postings, {len(merged)} unique relevant in total.")
    return {"postings": merged, "notes": notes}


def route_after_fetch(state: State):
    enough = len(state["postings"]) >= MIN_POSTINGS
    return "analyse" if enough or state.get("attempt", 0) >= MAX_RETRIES else "broaden"


def broaden(state: State):
    return {"attempt": state.get("attempt", 0) + 1,
            "notes": [f"Too few postings ({len(state['postings'])}); broadening search (retry {state.get('attempt', 0) + 1}/{MAX_RETRIES})."]}


def _canon(skill: str) -> str:
    k = skill.strip().lower()
    return ALIASES.get(k, k)


def analyse(state: State):
    """Skills are extracted by the LLM in batches. Salary/demand numbers are computed in plain Python."""
    postings = state["postings"][:MAX_ANALYSE]
    notes = []
    if len(state["postings"]) < MIN_POSTINGS:
        notes.append(f"Only {len(postings)} relevant postings found after {state.get('attempt', 0)} broadened searches; "
                     "findings are limited.")
    skills, display, covered = Counter(), {}, 0
    for start in range(0, len(postings), BATCH_SIZE):
        batch = postings[start:start + BATCH_SIZE]
        text = "\n".join(f"[{i}] {p['title']} | {p['description'][:400]}" for i, p in enumerate(batch))
        try:
            res = ask(BatchResult, "For each job posting list up to 8 skills (tools, technologies, professional skills) "
                                   "it asks for. Use ONE canonical name per skill (e.g. 'PostgreSQL' not 'Postgres'). "
                                   f"Return one entry for EVERY posting ({len(batch)} entries, indexes 0-{len(batch) - 1}), "
                                   f"using an empty list if no skills are mentioned.\n\n{text}")
        except Exception as e:
            notes.append(f"Skill analysis failed for batch starting at {start}: {e}")
            continue
        covered += len({i.index for i in res.postings if i.skills})
        for item in res.postings:
            for s in {_canon(x) for x in item.skills if x.strip()}:  # set -> counted once per posting
                skills[s] += 1
                display.setdefault(s, s.upper() if len(s) <= 3 else s.title())

    notes.append(f"Skills were extracted for {covered} of {len(postings)} postings; skill counts may be undercounted.")
    # demand
    now = datetime.now(timezone.utc)
    ages = []
    for p in postings:
        try:
            ages.append((now - datetime.fromisoformat(p["created"].replace("Z", "+00:00"))).days)
        except ValueError:
            pass
    # salary: only real (non-predicted) salaries; values under 500 are treated as hourly -> annual
    pay = []
    for p in postings:
        if p["salary_min"] and not p["salary_predicted"]:
            mid = (p["salary_min"] + (p["salary_max"] or p["salary_min"])) / 2
            pay.append(mid * 2080 if mid < 500 else mid)
    n = len(postings)
    stats = {"relevant_postings": n,
             "median_posting_age_days": statistics.median(ages) if ages else None,
             "posted_last_14_days": sum(a <= 14 for a in ages),
             "top_employers": Counter(p["company"] for p in postings if p["company"]).most_common(5),
             "salary_disclosed_postings": len(pay),
             "salary_disclosed_share_pct": round(100 * len(pay) / n) if n else 0,
             "currency": CURRENCY.get(state["plan"]["country"], "local currency"), "pay_period": "annual",
             "top_skills": [(display[s], c) for s, c in skills.most_common(10)]}
    if len(pay) >= 4:
        q = statistics.quantiles(pay, n=4)
        stats.update(salary_median=round(statistics.median(pay)), salary_p25=round(q[0]), salary_p75=round(q[2]))
    return {"final": {"stats": stats}, "notes": notes}


def _confidence(n: int) -> str:
    return "High" if n >= HIGH else "Medium" if n >= MEDIUM else "Low"


def write_brief(state: State):
    stats, n = state["final"]["stats"], state["final"]["stats"]["relevant_postings"]
    if n == 0:  # nothing found (API down or very niche role): return an honest empty brief, no LLM call
        brief = Brief(summary="No relevant job postings could be retrieved, so no market conclusions are possible.",
                      insights=[Insight(finding="No postings found.", postings_behind=0, confidence="Low")],
                      recommendations=Recommendations(job_title=state["request"]["role"], salary_band="Unknown", top_skills=[]),
                      hiring_outlook="Competitive", outlook_reason="Not enough data to judge; defaulting to the neutral value.")
    else:
        brief = ask(Brief, "Write a talent market brief using ONLY these computed stats. Do not invent numbers.\n"
                           f"Request: {state['request']}  Plan assumptions: {state['plan']['assumptions']}\n"
                           f"Stats: {json.dumps(stats)}\n"
                           "Give 4-6 insights (postings_behind must come from the stats: relevant_postings, "
                           "salary_disclosed_postings, or a skill's count). Salary band = p25 to p75 with currency and period. "
                           "Outlook guide: Favourable = few postings per employer and pay not unusually high; "
                           "Competitive = many employers and many postings; Hard to fill = scarce skills, very high demand or premium pay.")
    for i in brief.insights:  # confidence is set by code so it is consistent and explainable
        i.postings_behind = max(0, min(i.postings_behind, n))
        i.confidence = _confidence(i.postings_behind)
    run_notes = {"questions_asked": state.get("questions", []), "answers_given": state.get("answers", []),
                 "postings_analysed": min(n, MAX_ANALYSE), "assumptions": state["plan"]["assumptions"],
                 "log": state.get("notes", [])}
    return {"final": {**brief.model_dump(), "stats": stats, "run_notes": run_notes}}


# ---------------------------------------------------------------- graph
def build_graph():
    g = StateGraph(State)
    for name, fn in [("check_request", check_request), ("ask_user", ask_user), ("plan", plan), ("fetch", fetch),
                     ("broaden", broaden), ("analyse", analyse), ("write_brief", write_brief)]:
        g.add_node(name, fn)
    g.add_edge(START, "check_request")
    g.add_conditional_edges("check_request", route_after_check, ["ask_user", "plan"])   # decision 1: clear?
    g.add_edge("ask_user", "plan")
    g.add_edge("plan", "fetch")
    g.add_conditional_edges("fetch", route_after_fetch, ["broaden", "analyse"])          # decision 2: enough postings?
    g.add_edge("broaden", "fetch")
    g.add_edge("analyse", "write_brief")
    g.add_edge("write_brief", END)
    return g.compile(checkpointer=MemorySaver())  # checkpointer lets a paused run resume on the same thread


# ---------------------------------------------------------------- output + CLI
def to_markdown(b: dict) -> str:
    s, r, rn = b["stats"], b["recommendations"], b["run_notes"]
    md = [f"# Talent Market Brief\n\n## Summary\n{b['summary']}\n\n## Insights"]
    md += [f"- **[{i['confidence']}]** {i['finding']} _(based on {i['postings_behind']} postings)_" for i in b["insights"]]
    md += [f"\n## Recommendations\n- **Job title:** {r['job_title']}\n- **Salary band:** {r['salary_band']}",
           f"- **Lead the job description with:** {', '.join(r['top_skills'])}",
           f"\n## Hiring outlook: {b['hiring_outlook']}\n{b['outlook_reason']}", "\n## Run notes",
           f"- Postings analysed: {rn['postings_analysed']}"]
    md += [f"- Question: {q}  \n  Answer: {a}" for q, a in zip(rn["questions_asked"], rn["answers_given"])]
    md += [f"- Assumption: {a}" for a in rn["assumptions"]] + [f"- {x}" for x in rn["log"]]
    return "\n".join(md) + "\n"

def show_graph(app):
    """Print the LangGraph workflow in the terminal"""
    g = app.get_graph()
    print("\n" + "=" * 60 + "\nLANGGRAPH WORKFLOW\n" + "=" * 60)
    try:
        print(g.draw_ascii())  # ASCII drawing, needs the 'grandalf' package
    except ImportError:
        print("(run 'pip install grandalf' for the drawing; showing edge list instead)")
    print("\nEdges:")
    for e in g.edges:
        print(f"  {e.source} -> {e.target}" + ("   [conditional]" if e.conditional else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("role")
    ap.add_argument("location")
    ap.add_argument("--details", default="", help="optional: seniority, remote/on-site, currency")
    ap.add_argument("--out", help="output folder (default samples/<role>_<location>)")
    a = ap.parse_args()

    app = build_graph()
    config = {"configurable": {"thread_id": "run-1"}}
    result = app.invoke({"request": {"role": a.role, "location": a.location, "details": a.details},
                         "attempt": 0, "postings": [], "notes": []}, config)
    while result.get("__interrupt__"):  # graph is paused: ask the user, then resume the same thread
        questions = result["__interrupt__"][0].value["questions"]
        print("\nI need a bit more information:")
        answers = [input(f"  {q}\n  > ") for q in questions]
        result = app.invoke(Command(resume=answers), config)

    brief = result["final"]
    out = a.out or os.path.join("samples", re.sub(r"\W+", "_", f"{a.role}_{a.location}").lower())
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "brief.json"), "w") as f:
        json.dump(brief, f, indent=2)
    md = to_markdown(brief)
    with open(os.path.join(out, "brief.md"), "w") as f:
        f.write(md)
    print("\n" + md + f"\nSaved to {out}/")
    show_graph(app)

if __name__ == "__main__":
    main()