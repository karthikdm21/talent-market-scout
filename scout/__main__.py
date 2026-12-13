import argparse
import json
import os
from pathlib import Path
from uuid import uuid4
from dotenv import load_dotenv
from langgraph.types import Command
from .graph import build_graph
from .fixtures import DemoJobs, DemoModel
from .jobs import Adzuna

def markdown(b, offline=False):
    def line(s):
        return str(s).replace("\n", " ").replace("<","&lt;").replace(">","&gt;")
    lines=["# Talent Market Scout", ""]
    if offline: lines += ["> Synthetic offline example; not real job-market evidence.", ""]
    lines += [line(b["summary"]), "", "## Insights"]
    for i in b["insights"]:
        ids=", ".join(i["evidence_ids"])
        lines.append(f"- **{i['confidence']}** ({i['postings']} postings): {line(i['finding'])}" +
                     (f" | Evidence: {line(ids)}" if ids else ""))
    r=b["recommendations"]
    lines += ["", "## Recommendations", f"- Title: {line(r['title'])}",
              f"- Annual salary band: {line(r['salary_band_annual']) if r['salary_band_annual'] else 'Not enough comparable data'} {line(r['currency'])}",
              f"- Lead skills: {line(', '.join(r['lead_skills'])) or 'Insufficient evidence'}",
              f"- {line(r['salary_note'])}", "", "## Hiring outlook",
              f"**{b['hiring_outlook']}**: {b['outlook_reason']}", "", "## Run notes",
              f"- Relevant postings analysed: {b['run_notes']['postings_analysed']}"]
    lines += [f"- {line(n)}" for n in b["run_notes"]["assumptions_and_limits"]]
    for t in b["run_notes"]["questions_and_answers"]:
        lines += [f"- Asked: {line(' / '.join(t['questions']))}", f"  - Answer: {line(t['answer'])}"]
    for call in b["run_notes"]["calls"]:
        lines.append(f"- Search: {line(json.dumps(call, ensure_ascii=False))}")
    lines += ["", "## Evidence index"]
    for p in b["sources"]:
        lines.append(f"- `{line(p['id'])}` {line(p['title'])} | {line(p['employer'])}" +
                     (f" | {line(p['url'])}" if p["url"] else ""))
    return "\n".join(lines)+"\n"

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("request", help="Role, city, and any hiring constraints")
    ap.add_argument("--offline", action="store_true", help="Synthetic fixture mode, no credentials or network")
    ap.add_argument("--output", default="out/run", help="Output prefix for .json and .md")
    ap.add_argument("--answer", action="append", default=[], help="Pre-supply a clarification answer; repeat only as needed")
    cfg=ap.parse_args()
    load_dotenv(override=False)
    if cfg.offline:
        model, jobs = DemoModel(), DemoJobs()
    else:
        required=["OPENAI_API_KEY","ADZUNA_APP_ID","ADZUNA_APP_KEY","OPENAI_MODEL"]
        missing=[k for k in required if not os.getenv(k)]
        if missing: ap.error("Missing .env settings: "+", ".join(missing))
        from langchain_openai import ChatOpenAI
        model=ChatOpenAI(model=os.environ["OPENAI_MODEL"],timeout=35,max_retries=1)
        jobs=Adzuna(os.environ["ADZUNA_APP_ID"],os.environ["ADZUNA_APP_KEY"])
    graph=build_graph(model,jobs)
    config={"configurable":{"thread_id":str(uuid4())}}
    state=graph.invoke({"request":cfg.request[:2000]},config)
    for_count=iter(cfg.answer)
    while state.get("__interrupt__"):
        payload=state["__interrupt__"][0].value
        print("More details needed:")
        for q in payload["questions"]: print(" -",q)
        answer=next(for_count,None)
        if answer is None:
            try: answer=input("Your answer: ")
            except EOFError: ap.error("A reply is required. Re-run interactively or use --answer.")
        state=graph.invoke(Command(resume=answer),config)
    b=state["brief"]
    if cfg.offline:
        b["run_notes"]["assumptions_and_limits"].insert(0,"Synthetic offline example; not real market data.")
        b["run_notes"]["mode"]="synthetic"
    else:
        b["run_notes"]["mode"]="live"
    prefix=Path(cfg.output)
    prefix.parent.mkdir(parents=True,exist_ok=True)
    for suffix,value in [(".json",json.dumps(b,ensure_ascii=False,indent=2)+"\n"),(".md",markdown(b,cfg.offline))]:
        Path(str(prefix)+suffix).write_text(value,encoding="utf-8")
    print(f"Written: {prefix}.json and {prefix}.md")

if __name__=="__main__": main()
