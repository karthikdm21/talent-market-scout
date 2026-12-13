from datetime import datetime, timezone
import httpx
import pytest
from langgraph.types import Command
from scout.fixtures import DemoJobs, DemoModel
from scout.graph import build_graph
from scout.market import Posting, dedupe, metrics
from scout.jobs import Adzuna, JobsError

def run(graph, request, thread="t"):
    config={"configurable":{"thread_id":thread}}
    return graph.invoke({"request":request},config), config

def test_clear_starts_fetch_and_returns_evidence():
    jobs=DemoJobs()
    result,_=run(build_graph(DemoModel(),jobs),"Data Analyst, Bangalore")
    b=result["brief"]
    assert not result.get("__interrupt__")
    assert len(jobs.calls)==2 and b["run_notes"]["postings_analysed"]==24
    assert b["recommendations"]["currency"]=="INR"
    ids={x["id"] for x in b["sources"]}
    assert all(set(i["evidence_ids"])<=ids and len(i["evidence_ids"])==i["postings"] for i in b["insights"])

def test_real_checkpoint_pause_resume_and_repeated_vague_reply():
    jobs=DemoJobs()
    graph=build_graph(DemoModel(),jobs)
    initial,cfg=run(graph,"Engineer, Texas")
    assert len(initial["__interrupt__"][0].value["questions"])==2 and not jobs.calls
    assert graph.get_state(cfg).next == ("clarify",)
    again=graph.invoke(Command(resume="not sure"),cfg)
    assert again["__interrupt__"] and not jobs.calls
    final=graph.invoke(Command(resume="Software engineer in Austin, Texas"),cfg)
    assert final["brief"]["run_notes"]["postings_analysed"]==24
    assert len(final["brief"]["run_notes"]["questions_and_answers"])==2
    assert all(call[1:3]==("Austin","us") for call in jobs.calls)

def test_no_geography_guess_after_clarification_limit():
    jobs=DemoJobs()
    graph=build_graph(DemoModel(),jobs)
    result,cfg=run(graph,"Engineer, Texas")
    for _ in range(3): result=graph.invoke(Command(resume="not sure"),cfg)
    assert not jobs.calls and result["brief"]["run_notes"]["postings_analysed"]==0

def test_thin_samples_cap_broadening():
    jobs=DemoJobs(1)
    result,_=run(build_graph(DemoModel(),jobs),"Data Analyst, Bangalore")
    assert result["attempt"]==2 and len(jobs.calls)==6
    assert result["brief"]["run_notes"]["postings_analysed"]==2
    assert any("Thin sample" in s for s in result["brief"]["run_notes"]["assumptions_and_limits"])

def test_large_sample_is_batched():
    model=DemoModel()
    result,_=run(build_graph(model,DemoJobs(110)),"Data Analyst, Bangalore")
    assert max(model.batch_sizes)==25 and sum(model.batch_sizes)==220
    assert result["brief"]["run_notes"]["postings_analysed"]==220

def test_metrics_dedupe_aliases_and_missing_pay():
    common=dict(title="Developer",currency="USD",created="2026-12-01T09:00:00Z")
    def p(i,**kw): return Posting(id=str(i),**common,**kw)
    rows=dedupe([p(1,low=50,high=60,period="hourly"),p(1),p(2,low=50000,high=70000,predicted=True),
                 p(3,low=200000,high=200000,period="unknown"),p(4,low=9000,high=4000)])
    m=metrics(rows,{"1":["postgres","PostgreSQL"],"2":["PostgreSQL"]},"USD",datetime(2026,12,12,tzinfo=timezone.utc))
    assert m["salary_median"]==114400 and m["pay_ids"]==["1"] and m["band"] is None
    assert m["skills"]==[("PostgreSQL",["1","2"])]
    assert m["disclosed"]==["1","3"] and len(m["recent"])==4

@pytest.mark.parametrize("status",[429,500])
def test_api_errors_redact_key(monkeypatch,status):
    client=httpx.Client(transport=httpx.MockTransport(lambda req:httpx.Response(status)),follow_redirects=False)
    monkeypatch.setattr("scout.jobs.httpx.Client",lambda **_:client)
    with pytest.raises(JobsError,match=f"HTTP {status}") as caught:
        Adzuna("privateid","privatekey").search(title="Developer",where="Austin",country="us",days=30,page=1)
    assert "privatekey" not in str(caught.value)

def test_failure_falls_back_to_low_evidence():
    class Unavailable(DemoJobs):
        def search(self,**kw): raise JobsError("Adzuna timed out")
    result,_=run(build_graph(DemoModel(),Unavailable()),"Data Analyst, Bangalore")
    assert result["brief"]["run_notes"]["postings_analysed"]==0
    assert result["attempt"]==2 and len(result["calls"])==6

def test_api_success_normalizes_and_skips_invalid_rows(monkeypatch):
    def handle(req):
        assert req.url.host=="api.adzuna.com"
        assert req.url.path.endswith("/in/search/2")
        assert req.url.params["where"]=="Bangalore"
        return httpx.Response(200,json={"results":[{"id":"a","title":"Analyst",
          "company":{"display_name":"Example"},"salary_min":500000,
          "salary_max":700000,"salary_is_predicted":"0",
          "redirect_url":"https://www.adzuna.in/details/a"}, {"description":"no id"}]})
    client=httpx.Client(transport=httpx.MockTransport(handle))
    monkeypatch.setattr("scout.jobs.httpx.Client",lambda **_:client)
    p,=Adzuna("id","key").search(title="Analyst",where="Bangalore",country="in",days=30,page=2)
    assert p.id=="in:a" and p.currency=="INR" and not p.predicted and p.high==700000
