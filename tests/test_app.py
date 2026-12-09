"""Integration tests for the FastAPI web application (app.py)."""

from fastapi.testclient import TestClient

from app import app


def test_root_and_metadata_endpoints():
    with TestClient(app) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert "H01" in root.text

        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["records_count"] == 925
        assert health["classifier_classes_count"] == 11

        cfg = client.get("/api/config").json()
        assert cfg["topic"] == "H01"
        assert cfg["supported_language"] == "lt"

        examples = client.get("/api/examples").json()
        assert len(examples["examples"]) == 20

        analytics = client.get("/api/analytics").json()
        assert analytics["data_prep"]["prepared_count"] == 925
        assert "retrieval_eval" in analytics
        assert "classifier_eval" in analytics


def test_search_endpoint_single_ab_and_custom_params():
    with TestClient(app) as client:
        # Single hybrid search with only_with_answers=True and top_k=3
        res = client.post(
            "/api/search",
            json={
                "query": "Neveikia gatvės apšvietimas",
                "mode": "hybrid",
                "top_k": 3,
                "only_with_answers": True,
            },
        )
        assert res.status_code == 200
        payload = res.json()
        assert payload["compare_ab"] is False
        assert payload["classification"]["status"] == "ok"
        assert payload["classification"]["predicted_category"] == "Apšvietimo gedimai"
        assert len(payload["retrieval"]["results"]) == 3
        assert all(r["has_answer"] for r in payload["retrieval"]["results"])

        # A/B comparison mode
        ab = client.post(
            "/api/search",
            json={
                "query": "Ant pastato sienos pripaišyta nelegalių piešinių",
                "compare_ab": True,
                "top_k": 5,
            },
        )
        assert ab.status_code == 200
        ab_data = ab.json()
        assert ab_data["compare_ab"] is True
        assert len(ab_data["baseline"]["results"]) == 5
        assert len(ab_data["improved"]["results"]) == 5
        assert any(r["report_type"] == "Grafičiai" for r in ab_data["improved"]["results"])

        # Unsupported rejection
        rej = client.post(
            "/api/search",
            json={"query": "Kaip pasigaminti picos tešlą namuose?", "compare_ab": True},
        )
        assert rej.status_code == 200
        rej_data = rej.json()
        assert rej_data["improved"]["status"] == "rejected"
        assert rej_data["improved"]["results"] == []
