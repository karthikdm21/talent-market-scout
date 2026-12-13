"""Offline synthetic plumbing fixtures. Nothing here is labor-market evidence."""
import json
from datetime import datetime, timezone, timedelta
from types import SimpleNamespace
from .graph import Intake, Plan, Label, Labels
from .market import Posting
from .jobs import COUNTRIES

class DemoJobs:
    def __init__(self, size=12):
        self.size = size
        self.calls = []

    def search(self, *, title, where, country, days, page):
        self.calls.append((title, where, country, days, page))
        return [Posting(id=f"fixture:{country}:{page}:{idx}", title=title,
                        employer=f"Fictional Employer {idx % 4 + 1}", location=where,
                        description=f"Synthetic posting {page}-{idx}: experience with SQL, Python, Postgres and PostgreSQL.",
                        created=(datetime.now(timezone.utc)-timedelta(days=idx % 45)).isoformat(),
                        currency=COUNTRIES[country], low=40000+idx*500 if idx % 3 else None,
                        high=60000+idx*500 if idx % 3 else None)
                for idx in range(self.size)]

class DemoModel:
    def __init__(self):
        self.batch_sizes = []

    def with_structured_output(self, schema):
        def invoke(messages):
            d=json.loads(messages[-1][1])
            if schema is Intake:
                q=d["request"]
                turns=d["prior_questions_and_answers"]
                if q == "Engineer, Texas" and not any("austin" in turn["answer"].lower() for turn in turns):
                    return Intake(questions=["Which kind of engineer?", "Which city in Texas, or statewide?"])
                if q == "Engineer, Texas":
                    return Intake(role="Software Engineer",location="Austin",country="us")
                return Intake(role="Data Analyst",location="Bangalore",country="in")
            if schema is Plan: return Plan(titles=[d["role"]])
            self.batch_sizes.append(len(d["postings"]))
            return Labels(items=[Label(id=p["id"],relevant=True,skills=["Python","SQL","Postgres","PostgreSQL"])
                                 for p in d["postings"]])
        return SimpleNamespace(invoke=invoke)

    def bind_tools(self, bindings):
        def invoke(messages):
            title = json.loads(messages[-1][1]).get("previous_queries", [])
            sys=messages[0][1]
            if not title:
                import ast
                selected = ast.literal_eval(sys.split("Allowed titles ",1)[1].split("; page",1)[0])[0]
            else:
                selected=title[0]["title"]
            return SimpleNamespace(tool_calls=[{"name":bindings[0].name,"args":{"title":selected,"page":p}} for p in [1,2]])
        return SimpleNamespace(invoke=invoke)
