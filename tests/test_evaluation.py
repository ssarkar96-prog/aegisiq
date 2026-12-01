from aegisiq.evaluation.run_eval import evaluate, load_cases


def test_evaluation_quality_gate(svc, settings):
    report = evaluate(svc, load_cases(settings.eval_path))
    failed = {k: g for k, g in report["gate"].items() if not g["passed"]}
    assert not failed, failed
    assert report["metrics"]["overall.cases"] >= 100
