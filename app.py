"""Minimal web UI for the Talent Market Scout agent.  Run:  streamlit run app.py"""
import json
import uuid
import os
import streamlit as st
from langgraph.types import Command

from agent import build_graph, to_markdown   # reuse the same graph and brief formatter

for key in ["GOOGLE_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY", "MODEL"]:
    if key in st.secrets:
        os.environ[key] = str(st.secrets[key])
st.set_page_config(page_title="Talent Market Scout", page_icon="🔎")
st.title("🔎 Talent Market Scout Agent")
st.caption("Enter a hiring request. If it is vague, the agent pauses and asks you questions.")

# Build the graph once per browser session. MemorySaver keeps the paused run in memory.
if "app" not in st.session_state:
    st.session_state.app = build_graph()
    st.session_state.config = None
    st.session_state.result = None
app = st.session_state.app


def run(graph_input):
    """Run or resume the graph on the current thread and store the result."""
    with st.spinner("Agent is working (fetching and analysing postings)..."):
        try:
            st.session_state.result = app.invoke(graph_input, st.session_state.config)
        except Exception as e:
            st.session_state.result = {"error": str(e)}


# ---------------------------------------------------------------- step 1: the request form
with st.form("request"):
    role = st.text_input("Role", placeholder="e.g. Data Analyst  (or just 'Engineer' to see the pause)")
    location = st.text_input("Location", placeholder="e.g. Bangalore  (or 'Texas')")
    details = st.text_input("Optional details", placeholder="seniority, remote/on-site, currency")
    start = st.form_submit_button("Generate market brief")

if start:
    if not role.strip() or not location.strip():
        st.warning("Please enter both a role and a location.")
    else:
        st.session_state.config = {"configurable": {"thread_id": str(uuid.uuid4())}}  # new thread per request
        run({"request": {"role": role.strip(), "location": location.strip(), "details": details.strip()},
             "attempt": 0, "postings": [], "notes": []})

result = st.session_state.result

# ---------------------------------------------------------------- step 2: show what the graph returned
if result:
    if "error" in result:
        st.error(f"Something went wrong: {result['error']}")

    elif result.get("__interrupt__"):
        # The graph is PAUSED at interrupt(): show its questions and resume with the answers.
        st.subheader("I need a bit more information")
        questions = result["__interrupt__"][0].value["questions"]
        with st.form("answers"):
            answers = [st.text_input(q, key=f"answer_{i}") for i, q in enumerate(questions)]
            resume = st.form_submit_button("Continue")
        if resume:
            run(Command(resume=answers))
            st.rerun()

    elif "final" in result:
        brief = result["final"]
        st.success("Market brief ready")
        c1, c2, c3 = st.columns(3)
        c1.metric("Postings analysed", brief["run_notes"]["postings_analysed"])
        c2.metric("Hiring outlook", brief["hiring_outlook"])
        c3.metric("Salary disclosed", f"{brief['stats']['salary_disclosed_share_pct']}%")

        st.markdown(to_markdown(brief))

        d1, d2 = st.columns(2)
        d1.download_button("Download JSON", json.dumps(brief, indent=2), "brief.json", "application/json")
        d2.download_button("Download Markdown", to_markdown(brief), "brief.md", "text/markdown")

        with st.expander("Show LangGraph workflow"):
            g = app.get_graph()
            try:
                st.code(g.draw_ascii())
            except Exception:
                st.write([f"{e.source} -> {e.target}" + (" [conditional]" if e.conditional else "") for e in g.edges])