import re
from datetime import datetime, timezone
from statistics import median, quantiles
from urllib.parse import urlsplit
from pydantic import BaseModel, Field

class Posting(BaseModel):
    id: str
    title: str
    employer: str = ""
    location: str = ""
    description: str = ""
    created: str = ""
    url: str = ""
    low: float | None = None
    high: float | None = None
    predicted: bool = False
    currency: str
    period: str = "annual"

class Insight(BaseModel):
    finding: str
    confidence: str
    postings: int
    evidence_ids: list[str] = Field(default_factory=list)

class Brief(BaseModel):
    summary: str
    insights: list[Insight]
    recommendations: dict
    hiring_outlook: str
    outlook_reason: str
    run_notes: dict
    sources: list[dict]

ALIASES = {"postgres":"PostgreSQL","postgresql":"PostgreSQL","ms sql":"SQL Server",
           "amazon web services":"AWS","aws":"AWS","powerbi":"Power BI",
           "power bi":"Power BI","k8s":"Kubernetes","js":"JavaScript",
           "javascript":"JavaScript","scikit learn":"scikit-learn","sklearn":"scikit-learn"}

def confidence(n: int) -> str:
    return "High" if n >= 30 else "Medium" if n >= 10 else "Low"

def normalize_skill(s: str) -> str:
    clean = re.sub(r"\s+", " ", s.strip().lower().replace("–", "-"))
    return ALIASES.get(clean, clean)

def dedupe(rows: list[Posting]) -> list[Posting]:
    ids, links, fingerprints, out = set(), set(), set(), []
    for p in rows:
        u = urlsplit(p.url)
        link = (u.netloc.lower(), u.path.rstrip("/")) if u.netloc and u.path else None
        norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
        desc = norm(p.description)
        f = (norm(p.title), norm(p.employer), norm(p.location), desc) if len(desc) >= 60 else None
        if p.id in ids or (link and link in links) or (f and f in fingerprints):
            continue
        ids.add(p.id)
        if link: links.add(link)
        if f: fingerprints.add(f)
        out.append(p)
    return out

def metrics(rows, tags, currency, now=None):
    now = now or datetime.now(timezone.utc)
    recent, dated, paid, disclosed, skipped = [], [], [], [], []
    employers, skills = {}, {}
    for p in rows:
        try:
            d = datetime.fromisoformat(p.created.replace("Z", "+00:00"))
            days = (now - (d if d.tzinfo else d.replace(tzinfo=timezone.utc))).days
            if days >= 0:
                dated.append(p.id)
                if days <= 30: recent.append(p.id)
        except ValueError:
            pass
        if p.employer and p.employer.lower() not in {"unknown", "not provided"}:
            employers.setdefault(p.employer.strip().lower(), [p.employer, []])[1].append(p.id)
        for k in {normalize_skill(s) for s in tags.get(p.id, []) if s.strip()}:
            skills.setdefault(k, []).append(p.id)
        if p.predicted or not p.low or not p.high or not (0 < p.low <= p.high):
            continue
        disclosed.append(p.id)
        factor = {"annual":1, "monthly":12, "weekly":52, "hourly":2080}.get(p.period)
        if factor and p.currency == currency:
            paid.append((p.id, (p.low + p.high) / 2 * factor))
        else:
            skipped.append(p.id)
    pay = [v for _, v in paid]
    quartiles = quantiles(pay, n=4, method="inclusive") if len(pay) >= 4 else None
    def top(groups):
        return sorted(groups.items(), key=lambda t: (-len(t[1]), t[0].lower()))[:5]
    return {"all_ids":[p.id for p in rows], "dated":dated, "recent":recent,
            "employers":sorted(employers.values(), key=lambda t: (-len(t[1]), t[0].lower()))[:5],
            "skills":top(skills), "tagged_ids":list(tags), "disclosed":disclosed,
            "pay_ids":[i for i,_ in paid], "salary_median":round(median(pay)) if pay else None,
            "band":[round(quartiles[0]), round(quartiles[2])] if quartiles else None,
            "skipped":skipped}
