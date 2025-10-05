from src.core.tiering.services.tiers_service import TiersService
from src.core.tiering.services.scoring_service import ScoringService


def test_scoring_service_compact_response(monkeypatch):
    # Stub tiers service to return fixed tiers
    svc = TiersService()

    class T:
        def __init__(self, tier, count, range):
            self.tier = tier
            self.count = count
            self.range = range

    def fake_get_or_compute_tiers(sector, indicator, group_label=None):
        return [T("T1", 10, (-1e9, 5)), T("T2", 10, (5, 1e9))]

    def fake_value_to_tier(tiers, value):
        return "T1" if value <= 5 else "T2"

    svc.get_or_compute_tiers = fake_get_or_compute_tiers  # type: ignore
    svc.value_to_tier = fake_value_to_tier  # type: ignore

    scorer = ScoringService(tiers_service=svc)
    companies = [{
        "taxcode": "XXX",
        "sector": "G",
        "STD_RTD97": 1,
        "STD_RTD74": 9999,
        "cluster_label": 2
    }]

    print(f"Input companies: {companies}")
    out = scorer.score_companies(companies)
    #print(f"Output scores: {out}")
    
    assert len(out) == 1
    assert out[0]["taxcode"] == "XXX"
    # Only non-null indicators included
    print(f"Output scores: {out}")
    indicators = {s["indicator"] for s in out[0]["scores"]}
    print(f"Indicators found: {indicators}")
    assert "STD_RTD97" in indicators
    assert "STD_RTD74" in indicators

