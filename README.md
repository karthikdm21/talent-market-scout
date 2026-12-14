# Talent Market Scout

A Python CLI that turns a hiring request into an evidence-indexed JSON and Markdown brief. It uses a LangGraph StateGraph, LangChain tool calling, a jobs API and Pydantic schemas.

**[Open the live Streamlit app](https://talent-market-scout021.streamlit.app/).** Choose Sample data to try the workflow or Live job postings with a reviewer code.

## Quick start (Windows, Python 3.12)

In PowerShell, open the extracted project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scout "Data Analyst, Bangalore" --offline --output out/clear
.\.venv\Scripts\python.exe -m scout "Engineer, pune" --offline --output out/clarified
```

At the second command's pause, enter: `Software engineer in Austin, Texas`.
Offline runs use synthetic data. They exercise the actual LangGraph pause/resume and reporting, but **do not satisfy the two live sample-run deliverables**.

## Real data

Copy `.env.example` to `.env`. Set your own `OPENAI_API_KEY`, a tool- and structured-output-capable `OPENAI_MODEL` available to your account, and your Adzuna `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`. Do not paste keys in chat or commit them. Live runs can incur model charges. This starter supports Adzuna markets IN, US, GB, CA, and AU.

```powershell
Copy-Item .env.example .env
# Edit .env locally, then run:
.\.venv\Scripts\python.exe -m scout "Data Analyst, Bangalore" --output samples/live_clear
.\.venv\Scripts\python.exe -m scout "Engineer, Texas" --output samples/live_clarified
```

Choose an available market and a title/city you can get real postings for. At the pause enter a specific role and location. Re-open the output to verify valid successful fetches, links, evidence counts and disclosure before submission. Check the API provider's terms before publishing sample data; the brief does not save posting descriptions.

## Workflow

```text
START -> intake -- clear --> plan -> fetch -> analyse -- enough or exhausted --> brief -> END
           |                          ^         |
           +--> clarify               +-- broaden
                  |  resume on same thread
                  +--> clarify, plan, or brief if still unresolved after 3 replies
```

- **Intake:** Typed state contains the original request, parsed scope, clarification history, search plan, attempt counter, posting records, relevance/skill annotations, call history, caveats and validated brief.
- **Clarify:** `interrupt()` yields questions before any jobs tool call. The CLI resumes with `Command(resume=...)` using the same thread ID and checkpointer. Memory checkpointing lasts for one process only.
- **Fetch:** LangChain exposes a single read-only Adzuna tool. The model selects approved title/page combinations. City/country stay fixed; at most two calls each round, and at most two broadening rounds. Broaden by time window or close title variants rather than silently changing location.
- **Analyse:** Deduplicate by ID, canonical posting path and matching listing text fingerprints. Classify relevance and extract skills in batches of 25, merge spelling aliases and count a skill at most once per listing. Code computes counts, median and quartiles; the model does not supply numbers.
- **Brief:** A Pydantic model validates the output that is rendered as Markdown or JSON. IDs point into the source list. Confidence reflects supporting sample size: High ≥30, Medium ≥10, Low otherwise; it is not a correctness guarantee.

## Limits

Adzuna returns an API sample, not a census or applicant-supply measure. Counts may miss jobs and residual cross-posts. Most descriptions are snippets, which can lower observed skill counts. Missing, predicted, or invalid pay is excluded; unknown periods and other currencies are not silently converted. Annualized ranges summarize posting midpoints, not actual wages; quartiles require four comparable ranges and recommended bands require ten. No FX assumptions. Hiring outlook is a conservative Competitive baseline (provisional on thin samples) because postings alone do not identify applicant supply or time-to-hire. A source/API or classification failure is noted, never replaced with synthetic data in live mode. Retry rounds are bounded. The sample is not a market-wide volume estimate.

Sources: [LangGraph interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts), [Adzuna API](https://developer.adzuna.com/), [ChatOpenAI integration](https://docs.langchain.com/oss/python/integrations/chat/openai).
