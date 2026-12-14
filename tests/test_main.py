from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import requests


def load_module():
    module_path = Path(__file__).resolve().parents[1] / "src" / "main.py"
    spec = importlib.util.spec_from_file_location("traffic_safety_main", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODULE = load_module()


def test_health_endpoint_contract():
    client = TestClient(MODULE.api)

    response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "Traffic Safety"
    assert payload["model_ready"] is True
    assert payload["overlay_ready"] is True
    assert payload["frames"] == 168
    assert isinstance(payload["live_providers"], list)
    assert any(provider["name"] == "nws" for provider in payload["live_providers"])


def test_predict_traffic_safety_shape_and_values():
    result = MODULE.predict_traffic_safety(
        lat=34.0522,
        lon=-118.2437,
        day_of_week=5,
        hour=17,
        month=9,
    )

    assert result["model_version"] == MODULE.MODEL_VERSION
    assert 0.0 <= result["risk_score"] <= 1.0
    assert result["risk_level"] in {"low", "moderate", "high", "extreme"}
    assert result["weather_source"] == "climatology"
    assert "weather" in result


def test_predict_traffic_safety_out_of_coverage_keeps_consistent_schema():
    in_coverage = MODULE.predict_traffic_safety(
        lat=34.0522,
        lon=-118.2437,
        day_of_week=5,
        hour=17,
        month=9,
    )
    # A point well outside the contiguous-US coverage area maps to no candidate cell.
    out_of_coverage = MODULE.predict_traffic_safety(
        lat=0.0,
        lon=0.0,
        day_of_week=5,
        hour=17,
        month=9,
    )

    assert out_of_coverage["risk_score"] == 0.0
    assert out_of_coverage["risk_level"] == "low"
    assert out_of_coverage["weather_source"] == "climatology"
    # Out-of-coverage responses must expose the same keys as in-coverage ones.
    assert set(out_of_coverage.keys()) == set(in_coverage.keys())
    assert "weather" in out_of_coverage
    # Coverage/confidence signal: in-area is backed by history, ocean is not.
    assert in_coverage["in_coverage"] is True
    assert 0.0 <= in_coverage["confidence"] <= 1.0
    assert out_of_coverage["in_coverage"] is False
    assert out_of_coverage["confidence"] == 0.0


def test_explain_prediction_attributes_factors():
    import predict

    explanation = predict.explain_prediction(
        lat=34.0522,
        lon=-118.2437,
        day_of_week=5,
        hour=17,
        month=9,
        temp_c=20.0,
        dewpoint_c=12.0,
        relative_humidity_pct=60.0,
        wind_speed_mps=3.0,
        wet_hour=0.0,
    )
    factors = explanation["factors"]
    assert {f["factor"] for f in factors} >= {"crash_history", "time_of_day", "season"}
    assert 0.0 <= explanation["baseline_risk"] <= 1.0

    # Out-of-coverage points cannot be explained.
    empty = predict.explain_prediction(
        lat=0.0, lon=0.0, day_of_week=5, hour=17, month=9,
        temp_c=20.0, dewpoint_c=12.0, relative_humidity_pct=60.0,
        wind_speed_mps=3.0, wet_hour=0.0,
    )
    assert empty["factors"] == []


def test_map_html_uses_local_static_assets():
    html = MODULE._map_html()

    assert '<div id="risk-map-shell"' in html
    assert 'data-config="' in html
    assert "Traffic Safety" in html
    assert 'id="layer-weather"' in html
    assert 'id="layer-weather-precip"' in html
    assert 'id="layer-weather-wind"' in html
    assert 'id="weather-legend"' in html


def test_document_html_includes_google_analytics_when_configured(monkeypatch):
    monkeypatch.setattr(MODULE, "GA_MEASUREMENT_ID", "G-R8ESFCMRPB")

    html = MODULE._document_html(title="Test", content="<p>ok</p>")

    assert "googletagmanager.com/gtag/js?id=G-R8ESFCMRPB" in html
    assert "gtag('config', 'G-R8ESFCMRPB');" in html


def test_document_html_has_social_sharing_meta():
    # Shared advisory/alert links should preview richly (title + description) when
    # pasted into Messages, Slack, or social — not render as a bare URL.
    html = MODULE._document_html(title="Road Risk Monitor | Developers", content="<p>ok</p>")

    assert '<meta property="og:type" content="website">' in html
    assert '<meta property="og:site_name" content="Road Risk Monitor">' in html
    # The preview title is the page's own title, so each page previews distinctly.
    assert '<meta property="og:title" content="Road Risk Monitor | Developers">' in html
    assert '<meta name="twitter:card" content="summary">' in html
    assert '<meta name="twitter:title" content="Road Risk Monitor | Developers">' in html
    # og/twitter descriptions reuse the one site description meta (no drift).
    assert html.count(MODULE.SITE_DESCRIPTION) == 3


def test_document_html_canonical_url_when_public_origin_configured(monkeypatch):
    monkeypatch.setattr(MODULE, "SITE_PUBLIC_URL", "https://roadriskmonitor.example")

    html = MODULE._document_html(title="T", content="<p>ok</p>", path="/alerts")

    assert '<link rel="canonical" href="https://roadriskmonitor.example/alerts">' in html
    assert '<meta property="og:url" content="https://roadriskmonitor.example/alerts">' in html


def test_og_image_served_as_png():
    client = TestClient(MODULE.api)
    resp = client.get("/traffic-safety-static/og-image.png")

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("image/png")
    # Standard 1200x630 share-card dimensions.
    from PIL import Image
    import io

    img = Image.open(io.BytesIO(resp.content))
    assert img.size == (1200, 630)


def test_document_html_og_image_when_public_origin_configured(monkeypatch):
    monkeypatch.setattr(MODULE, "SITE_PUBLIC_URL", "https://roadriskmonitor.example")
    html = MODULE._document_html(title="T", content="<p>ok</p>", path="/alerts")

    img = "https://roadriskmonitor.example/traffic-safety-static/og-image.png"
    assert f'<meta property="og:image" content="{img}">' in html
    assert f'<meta name="twitter:image" content="{img}">' in html
    assert '<meta property="og:image:width" content="1200">' in html
    assert '<meta property="og:image:height" content="630">' in html
    # A card with an image uses the large-image Twitter layout.
    assert '<meta name="twitter:card" content="summary_large_image">' in html


def test_document_html_omits_og_image_when_unconfigured():
    html = MODULE._document_html(title="T", content="<p>ok</p>", path="/alerts")

    assert "og:image" not in html
    assert "twitter:image" not in html
    assert '<meta name="twitter:card" content="summary">' in html


def test_document_html_omits_canonical_when_unconfigured():
    # Default deployment has no public origin set: never emit a guessed canonical/og:url.
    html = MODULE._document_html(title="T", content="<p>ok</p>", path="/alerts")

    assert "rel=\"canonical\"" not in html
    assert "og:url" not in html


def test_document_html_has_skip_link():
    html = MODULE._document_html(title="T", content=MODULE._site_nav("map") + "<p>body</p>")

    assert '<a class="skip-link" href="#main-content">Skip to main content</a>' in html
    # The skip link is the first interactive element — it precedes the nav, and its
    # target sits right after the nav so activating it jumps past the nav.
    assert html.index('class="skip-link"') < html.index('class="site-chrome"')
    assert html.index('class="site-chrome"') < html.index('id="main-content"')


def test_site_nav_emits_skip_target():
    nav = MODULE._site_nav("map")
    assert '<div id="main-content" class="skip-anchor" tabindex="-1"></div>' in nav
    # Target comes after the nav itself.
    assert nav.index("site-nav") < nav.index("main-content")


def test_skip_link_target_present_on_rendered_pages():
    client = TestClient(MODULE.api)
    for path in ("/map", "/alerts", "/developers", "/contact"):
        body = client.get(path).text
        assert 'href="#main-content"' in body, path
        assert 'id="main-content"' in body, path
        assert body.index('class="skip-link"') < body.index('class="site-chrome"'), path


def test_site_nav_marks_active_page_for_assistive_tech():
    nav = MODULE._site_nav("alerts")

    # The active link carries aria-current="page"; others do not.
    assert '<a class="site-nav-link active" aria-current="page" href="/alerts">' in nav
    assert nav.count('aria-current="page"') == 1
    assert '<a class="site-nav-link" href="/map">' in nav


def test_site_nav_unknown_active_key_marks_nothing():
    # A page that isn't in the nav (e.g. /vru-card uses "model-card") must not crash
    # or mark a current item when the key matches no link.
    nav = MODULE._site_nav("nonexistent")
    assert "aria-current" not in nav


def test_favicon_served_as_svg():
    client = TestClient(MODULE.api)
    resp = client.get("/traffic-safety-static/favicon.svg")

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("image/svg+xml")
    import xml.etree.ElementTree as ET

    assert ET.fromstring(resp.text).tag.endswith("svg")  # well-formed SVG


def test_document_html_links_favicon():
    html = MODULE._document_html(title="T", content="<p>ok</p>")

    assert '<link rel="icon" href="/traffic-safety-static/favicon.svg' in html
    assert 'type="image/svg+xml">' in html


def test_robots_txt_served():
    client = TestClient(MODULE.api)
    resp = client.get("/robots.txt")

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/plain")
    assert "User-agent: *" in resp.text
    assert "Allow: /" in resp.text
    # No public origin configured by default, so no sitemap pointer.
    assert "Sitemap:" not in resp.text


def test_robots_txt_points_at_sitemap_when_public_origin_configured(monkeypatch):
    monkeypatch.setattr(MODULE, "SITE_PUBLIC_URL", "https://roadriskmonitor.example")
    client = TestClient(MODULE.api)

    assert "Sitemap: https://roadriskmonitor.example/sitemap.xml" in client.get("/robots.txt").text


def test_sitemap_404_when_unconfigured():
    client = TestClient(MODULE.api)
    assert client.get("/sitemap.xml").status_code == 404


def test_sitemap_lists_public_pages_when_configured(monkeypatch):
    import xml.etree.ElementTree as ET

    monkeypatch.setattr(MODULE, "SITE_PUBLIC_URL", "https://roadriskmonitor.example")
    client = TestClient(MODULE.api)
    resp = client.get("/sitemap.xml")

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/xml")
    root = ET.fromstring(resp.text)  # must be well-formed XML
    ns = "{http://www.sitemaps.org/schemas/sitemap/0.9}"
    locs = [el.text for el in root.iter(f"{ns}loc")]
    assert locs == [f"https://roadriskmonitor.example{p}" for p in MODULE.PUBLIC_PAGE_PATHS]


def test_public_page_paths_all_resolve():
    # Guards drift between the sitemap list and the actual page routes.
    client = TestClient(MODULE.api)
    for path in MODULE.PUBLIC_PAGE_PATHS:
        assert client.get(path).status_code == 200, path


def test_document_html_escapes_social_title():
    html = MODULE._document_html(title='A & B "quoted"', content="<p>ok</p>")

    assert 'content="A &amp; B &quot;quoted&quot;"' in html
    assert "A & B" not in html.split("<body>")[0]  # no unescaped title in <head>


def test_bootstrap_loader_looks_for_local_map_script():
    assert "bootstrapTrafficSafetyMap" in MODULE._map_bootstrap_js()


def test_tiles_are_served():
    client = TestClient(MODULE.api)

    response = client.get("/tiles/0/4/0/0.png")

    assert response.status_code == 200
    assert "image/png" in response.headers["content-type"]
    assert len(response.content) > 0


def test_weather_overlay_endpoint_uses_cached_payload(monkeypatch):
    monkeypatch.setattr(MODULE, "weather_overlay_assets_ready", lambda: True)
    monkeypatch.setattr(
        MODULE,
        "load_weather_overlay",
        lambda: {
            "layer_kind": "precip_probability_pct",
            "frame_labels": ["+0h", "+1h"],
            "available_layers": [
                {"id": "precipitation", "renderer": "raster"},
                {"id": "temperature", "renderer": "raster"},
                {"id": "wind", "renderer": "arrows"},
            ],
            "stations": [
                {
                    "lat": 34.0,
                    "lon": -118.0,
                    "precip_probability_pct": [10.0, 20.0],
                    "temp_c": [18.0, 19.0],
                    "wind_speed_mps": [4.0, 5.0],
                    "wind_dir_deg": [270.0, 275.0],
                }
            ],
        },
    )
    client = TestClient(MODULE.api)

    response = client.get("/weather-overlay/meta")

    assert response.status_code == 200
    payload = response.json()
    assert payload["layer_kind"] == "precip_probability_pct"
    assert len(payload["stations"]) == 1

def test_live_risk_endpoint_uses_mocked_snapshot(monkeypatch):
    snapshot = SimpleNamespace(
        provider="nws",
        provider_label="NWS",
        observed_or_forecast="observation",
        timestamp_local=datetime(2024, 9, 6, 17, 0, tzinfo=timezone.utc),
        forecast_hours=0,
        temp_c=22.0,
        dewpoint_c=15.0,
        relative_humidity_pct=63.0,
        wind_speed_mps=4.5,
        wet_hour=0.0,
        summary="Clear",
    )

    def fake_fetch_live_weather(lat: float, lon: float, forecast_hours: int, provider: str):
        assert provider == "auto"
        assert forecast_hours == 0
        return snapshot

    import predict

    monkeypatch.setattr(predict, "fetch_live_weather", fake_fetch_live_weather)
    client = TestClient(MODULE.api)

    response = client.get("/api/live-risk?lat=34.0522&lon=-118.2437&forecast_hours=0")

    assert response.status_code == 200
    payload = response.json()
    assert payload["live_provider"] == "nws"
    assert payload["weather_source"] == "live_observation"
    assert 0.0 <= payload["risk_score"] <= 1.0


def test_live_risk_endpoint_maps_network_errors_to_bad_gateway(monkeypatch):
    def raise_connection_error(lat: float, lon: float, forecast_hours: int, provider: str):
        raise requests.ConnectionError("provider unreachable")

    import predict

    monkeypatch.setattr(predict, "fetch_live_weather", raise_connection_error)
    client = TestClient(MODULE.api)

    response = client.get("/api/live-risk?lat=34.0522&lon=-118.2437")

    assert response.status_code == 502
    assert "weather provider request failed" in response.json()["detail"]


def test_live_risk_endpoint_rejects_unknown_provider():
    client = TestClient(MODULE.api)

    response = client.get("/api/live-risk?lat=34.0522&lon=-118.2437&provider=bogus")

    assert response.status_code == 400
    assert "unknown live weather provider" in response.json()["detail"]


def test_segment_risk_endpoint_rejects_unknown_provider():
    client = TestClient(MODULE.api)

    response = client.get(
        "/api/segment-risk"
        "?min_lat=33.9&max_lat=34.2&min_lon=-118.5&max_lon=-118.1&provider=bogus"
    )

    assert response.status_code == 400


def test_live_risk_endpoint_rejects_out_of_range_forecast_hours():
    client = TestClient(MODULE.api)

    too_far = client.get("/api/live-risk?lat=34.0522&lon=-118.2437&forecast_hours=999")
    negative = client.get("/api/live-risk?lat=34.0522&lon=-118.2437&forecast_hours=-1")

    assert too_far.status_code == 422
    assert negative.status_code == 422


def test_live_risk_endpoint_rejects_out_of_range_coordinates():
    client = TestClient(MODULE.api)

    bad_lat = client.get("/api/live-risk?lat=120.0&lon=-118.2437")
    bad_lon = client.get("/api/live-risk?lat=34.0522&lon=-200.0")

    assert bad_lat.status_code == 422
    assert bad_lon.status_code == 422


def test_responses_include_baseline_security_headers():
    client = TestClient(MODULE.api)

    response = client.get("/health")

    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["referrer-policy"] == "strict-origin-when-cross-origin"


def test_health_response_is_not_cacheable():
    client = TestClient(MODULE.api)

    response = client.get("/health")

    assert response.headers["cache-control"] == "no-store"


def test_about_and_contact_pages_render():
    client = TestClient(MODULE.api)

    about_response = client.get("/about")
    contact_response = client.get("/contact")

    assert about_response.status_code == 200
    assert "Public national datasets feed the forecast stack" in about_response.text
    assert "Dual-layer modeling balances national coverage with road-level detail" in about_response.text
    assert "This is a research and engineering prototype" in about_response.text
    assert "Predictions should not be used for operational decision-making without further validation." in about_response.text
    assert "End-to-end pipeline" in about_response.text
    assert "How raw records become a national risk layer" in about_response.text
    assert "Road Risk Monitor" in about_response.text
    assert contact_response.status_code == 200
    assert 'id="contact-form"' in contact_response.text
    assert "Send a message" in contact_response.text


def test_contact_submission_is_logged_when_email_forwarding_is_not_configured(monkeypatch, tmp_path):
    submission_path = tmp_path / "contact_submissions.jsonl"
    monkeypatch.setattr(MODULE, "CONTACT_SUBMISSIONS_PATH", submission_path)
    monkeypatch.setattr(MODULE, "CONTACT_EMAIL", "")
    monkeypatch.setattr(MODULE, "SMTP_HOST", "")

    client = TestClient(MODULE.api)
    response = client.post(
        "/api/contact",
        json={
            "name": "Test User",
            "email": "test@example.com",
            "organization": "Road Lab",
            "subject": "Pilot",
            "message": "We want to run a deployment pilot.",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["kind"] == "warning"
    assert submission_path.exists()
    stored = [json.loads(line) for line in submission_path.read_text(encoding="utf-8").splitlines()]
    assert len(stored) == 1
    assert stored[0]["name"] == "Test User"
