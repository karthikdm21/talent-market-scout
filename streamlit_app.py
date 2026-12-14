"""Streamlit front end for the existing Talent Market Scout graph."""
import hmac
import json
import os
from pathlib import Path
from uuid import uuid4

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from dotenv import load_dotenv
from langgraph.types import Command

from scout.__main__ import markdown
from scout.fixtures import DemoJobs, DemoModel
from scout.graph import ModelAccessUnavailable, build_graph
from scout.jobs import Adzuna


st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="centered")
load_dotenv(Path(__file__).with_name(".env"), override=False)
REQUIRED = ("OPENAI_API_KEY", "OPENAI_MODEL", "ADZUNA_APP_ID", "ADZUNA_APP_KEY")
ss = st.session_state


def setting(name):
    try:
        value = st.secrets.get(name)
    except (FileNotFoundError, StreamlitSecretNotFoundError):
        value = None
    return str(value or os.getenv(name, "")).strip()


def live_failure(brief, *, searched):
    if not searched:
        return "No search was run. Start over with a specific role, city, and country."
    notes = brief["run_notes"]
    calls = notes["calls"]
    if any(c.get("error") in {"Adzuna returned HTTP 401", "Adzuna returned HTTP 403"} for c in calls):
        return "Live search unavailable. The jobs provider rejected access. Check the Adzuna credentials."
    successful = [c for c in calls if "returned" in c and not c.get("error")]
    if not successful:
        return "Live search unavailable. No jobs query completed successfully. Try again later."
    if any(c["returned"] > 0 for c in successful) and not notes["postings_classified"]:
        return "Live search unavailable. Listings came back, but none could be analysed. Try again later."
    return None


def reset():
    for name in ("run", "error", "request", "answer"):
        ss.pop(name, None)


def advance(value, *, start=False, live=False):
    ss.pop("error", None)
    try:
        if start:
            if live:
                from langchain_openai import ChatOpenAI

                model = ChatOpenAI(model=setting("OPENAI_MODEL"), api_key=setting("OPENAI_API_KEY"),
                                   base_url=setting("OPENAI_API_BASE") or None, timeout=35, max_retries=1)
                jobs = Adzuna(setting("ADZUNA_APP_ID"), setting("ADZUNA_APP_KEY"))
            else:
                model, jobs = DemoModel(), DemoJobs()
            run = {
                "graph": build_graph(model, jobs, strict_model_access=live),
                "config": {"configurable": {"thread_id": str(uuid4())}},
                "live": live,
                "request": value,
            }
            graph_input = {"request": value}
        else:
            run = ss.run
            graph_input = Command(resume=value)
        with st.spinner("Running Talent Market Scout…"):
            result = run["graph"].invoke(graph_input, run["config"])
        pending = result.get("__interrupt__")
        run["questions"] = list(pending[0].value["questions"]) if pending else []
        run["brief"] = result.get("brief") if not pending else None
        if not pending and run["brief"] is None:
            raise RuntimeError("No brief was returned")
        run["failure"] = live_failure(run["brief"], searched=bool(result.get("plan"))) if (
            run["live"] and not pending
        ) else None
        ss.run = run
    except ModelAccessUnavailable:
        ss.pop("run", None)
        st.error("Live search unavailable. Check the configured model, its API key, and available credits.")
    except Exception:
        active_live = live if start else ss.get("run", {}).get("live", False)
        ss.pop("run", None)
        st.error("Live search unavailable. Try again or check the provider settings." if active_live else
                 "The offline demo could not finish. Start a fresh search.")



st.title("Talent Market Scout")
st.write("Turn a hiring request into a short market brief with evidence, salary notes, and limitations.")

if st.button("New search", on_click=reset, disabled="run" not in ss):
    pass

run = ss.get("run")
if not run:
    mode = st.radio("Data source", ["Sample data", "Live job postings"], horizontal=True)
    live = mode == "Live job postings"
    if live:
        st.caption("Search real Adzuna job listings for a role and location.")
        reviewer_code = setting("SCOUT_LIVE_ACCESS_CODE")
        if not all(setting(k) for k in REQUIRED) or not reviewer_code:
            st.error("Live search unavailable. The app owner needs to configure the provider settings.")
            st.stop()
        supplied = st.text_input("Reviewer code", type="password")
        if not supplied or not hmac.compare_digest(supplied.encode(), reviewer_code.encode()):
            st.info("Enter the reviewer code to unlock live searches.")
            st.stop()
    if not live:
        st.info("Sample mode uses fictional jobs. Try either example below to see the workflow.")
        sample = st.selectbox("Try an example", ["Engineer, Texas", "Data Analyst in Bangalore, India"])
    with st.form("search"):
        request = st.text_area("What role are you hiring for?", max_chars=2000,
                               placeholder="Role, location, and any hiring constraints") if live else sample
        if st.form_submit_button("Run search", type="primary"):
            if not request.strip():
                st.warning("Enter a hiring request first.")
            else:
                advance(request.strip(), start=True, live=live)
                if "run" in ss:
                    st.rerun()
else:
    st.caption(("Live job postings" if run["live"] else "Synthetic sample") + " · " + run["request"])
    if run.get("failure"):
        st.error(run["failure"])
        st.caption("No report was generated for this run.")
    elif run["questions"]:
        st.subheader("A few details first")
        for question in run["questions"]:
            st.text(question)
        if not run["live"] and run["request"] == "Engineer, Texas":
            st.caption("For this example, try: Software engineer in Austin, Texas.")
        with st.form("clarify", clear_on_submit=True):
            answer = st.text_area("Your answer", max_chars=1500)
            if st.form_submit_button("Continue search", type="primary"):
                if not answer.strip():
                    st.warning("Add an answer before continuing.")
                else:
                    advance(answer.strip())
                    if "run" in ss:
                        st.rerun()
                    else:
                        st.button("Back to search", on_click=reset)
    else:
        brief = dict(run["brief"])
        notes = dict(brief["run_notes"])
        notes["mode"] = "live" if run["live"] else "synthetic"
        brief["run_notes"] = notes
        if not run["live"]:
            st.info("This report uses fictional jobs, not market evidence.")
        elif any("error" in call for call in notes["calls"]) or any(
            n.startswith(("Analysis skipped", "Search model/tool routing failed",
                          "The model did not produce a valid search call"))
            for n in notes["assumptions_and_limits"]
        ):
            st.warning("Partial results: some search or analysis steps failed. See Run notes.")
        report = markdown(brief, offline=not run["live"])
        st.markdown(report)
        left, right = st.columns(2)
        left.download_button("Download Markdown", report, "market-brief.md", "text/markdown")
        right.download_button("Download JSON", json.dumps(brief, ensure_ascii=False, indent=2),
                              "market-brief.json", "application/json")
