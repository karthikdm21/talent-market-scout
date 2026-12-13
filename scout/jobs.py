import math
from urllib.parse import urlsplit
import httpx
from .market import Posting

COUNTRIES = {"in": "INR", "us": "USD", "gb": "GBP", "ca": "CAD", "au": "AUD"}

class JobsError(Exception):
    pass

class Adzuna:
    def __init__(self, app_id, key):
        self.app_id, self.key = app_id, key

    def search(self, *, title, where, country, days, page):
        try:
            with httpx.Client(timeout=12, follow_redirects=False) as c:
                r = c.get(f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}",
                          params={"app_id":self.app_id,"app_key":self.key,"what":title,
                                  "where":where,"max_days_old":days,"results_per_page":50},
                          headers={"Accept":"application/json"})
            if r.status_code != 200:
                raise JobsError(f"Adzuna returned HTTP {r.status_code}")
            raw = r.json()["results"]
            if not isinstance(raw, list): raise ValueError()
        except httpx.TimeoutException:
            raise JobsError("Adzuna timed out") from None
        except httpx.RequestError:
            raise JobsError("Adzuna network request failed") from None
        except (ValueError, KeyError, TypeError):
            raise JobsError("Adzuna response was unreadable") from None
        out = []
        def pay(v):
            try:
                f = float(v)
                return f if math.isfinite(f) and f > 0 else None
            except (ValueError, TypeError):
                return None
        for x in raw:
            if not isinstance(x, dict) or not x.get("id") or not x.get("title"):
                continue
            url = str(x.get("redirect_url") or "")[:1000]
            try:
                u = urlsplit(url)
                url = url if u.scheme == "https" and u.netloc else ""
            except ValueError:
                url = ""
            company = x.get("company") or {}
            loc = x.get("location") or {}
            out.append(Posting(id=f"{country}:{x['id']}", title=str(x["title"])[:200],
                               employer=str(company.get("display_name") or "")[:140] if isinstance(company,dict) else "",
                               location=str(loc.get("display_name") or "")[:140] if isinstance(loc,dict) else "",
                               description=str(x.get("description") or "")[:2400],
                               created=str(x.get("created") or ""),
                               url=url, low=pay(x.get("salary_min")), high=pay(x.get("salary_max")),
                               predicted=str(x.get("salary_is_predicted") or "0").lower() not in {"0","false"},
                               currency=COUNTRIES[country]))
        return out
