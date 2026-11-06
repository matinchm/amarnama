"""HTTP smoke tests that need no database: public pages, language switch, guest mode wiring."""

import re

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_landing_in_both_languages():
    assert "Amarnama" in client.get("/", cookies={"lang": "en"}).text
    response = client.get("/", cookies={"lang": "fa"})
    assert 'dir="rtl"' in response.text


def test_landing_needs_no_account():
    page = client.get("/", cookies={"lang": "en"}).text
    assert 'href="/projects"' in page                      # straight to the start page
    assert "/signup" not in page and "/login" not in page


def test_landing_renders_the_design_system_pieces():
    page = client.get("/", cookies={"lang": "en"}).text
    for marker in ('id="sk-workspace"', 'id="i-upload"', 'data-action="theme-toggle"', 'class="how"', 'class="features"'):
        assert marker in page
    assert "data-reveal" not in page      # no section is hidden until it scrolls into view


def test_auth_pages_lead_to_the_start_page_in_guest_mode():
    for path in ("/login", "/signup"):
        response = client.get(path, follow_redirects=False)
        assert response.status_code == 303 and response.headers["location"] == "/projects"


def test_ending_a_session_requires_the_csrf_token():
    assert client.post("/session/end").status_code == 403


def test_csrf_token_is_in_every_page():
    match = re.search(r'name="csrf-token" content="([^"]*)"', client.get("/").text)
    assert match and len(match.group(1)) > 20


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_pages_load_nothing_from_other_hosts():
    """Third-party hosts (Google Fonts, unpkg) are slow or blocked on many networks and stall the page."""
    import re

    html = client.get("/").text
    external = re.findall(r'(?:src|href)="(https?://[^"]+)"', html)
    assert [url for url in external if "testserver" not in url] == []
    for path in re.findall(r'(?:src|href)="https?://testserver(/static/[^"?]+)', html):
        assert client.get(path).status_code == 200, path     # every local asset (incl. fonts, htmx) exists


def test_versioned_static_files_are_cached():
    assert "immutable" in client.get("/static/css/base.css?v=1").headers["cache-control"]
    assert client.get("/static/css/base.css").headers["cache-control"] == "public, max-age=3600"
