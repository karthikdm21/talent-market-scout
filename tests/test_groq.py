from types import SimpleNamespace

from scout.fixtures import DemoJobs, DemoModel
from scout.graph import Labels, build_graph

def test_groq_recovers_from_rate_limit_and_invalid_large_batch(monkeypatch):
    waits = []
    monkeypatch.setattr("scout.graph.sleep", waits.append)

    class Limit(Exception):
        status_code = 429
        code = "rate_limit_exceeded"
        response = SimpleNamespace(headers={"retry-after": "3"})

    class GroqFixture(DemoModel):
        model_name = "openai/gpt-oss-20b"
        rate_limited = False

        def with_structured_output(self, schema, **kwargs):
            wrapped = super().with_structured_output(schema)
            if schema is not Labels:
                return wrapped
            assert kwargs == {"method": "function_calling"}
            def invoke(prompt):
                if not self.rate_limited:
                    self.rate_limited = True
                    raise Limit()
                result = wrapped.invoke(prompt)
                if len(result.items) > 3:
                    return Labels(items=result.items[:-1])
                return result
            return SimpleNamespace(invoke=invoke)

    model = GroqFixture()
    graph = build_graph(model, DemoJobs())
    final = graph.invoke({"request":"Data Analyst, Bangalore"},
                         {"configurable":{"thread_id":"groq-fixture"}})
    assert waits == [4]
    assert max(model.batch_sizes) == 6
    assert final["brief"]["run_notes"]["postings_analysed"] == 24
    assert len(final["brief"]["sources"]) == 24


def test_clear_city_does_not_require_the_model_to_guess_country():
    from scout.graph import Intake
    class ConfusedModel(DemoModel):
        def with_structured_output(self, schema, **kwargs):
            if schema is Intake:
                return SimpleNamespace(invoke=lambda _: Intake(questions=["Is India supported?"]))
            return super().with_structured_output(schema, **kwargs)
    graph = build_graph(ConfusedModel(), DemoJobs())
    result = graph.invoke({"request":"Data Analyst in Bangalore, India"},
                          {"configurable":{"thread_id":"clear-city"}})
    assert not result.get("__interrupt__")
    assert result["intake"]["country"] == "in"
    assert result["brief"]["run_notes"]["postings_analysed"] == 24
