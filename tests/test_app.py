"""HTTP smoke tests that need no database: public pages, language switch, sign-in and guest wiring."""

import re

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_landing_in_both_languages():
    assert "Amarnama" in client.get("/", cookies={"lang": "en"}).text
    response = client.get("/", cookies={"lang": "fa"})
    assert 'dir="rtl"' in response.text


def test_landing_leads_to_the_start_page_and_offers_sign_in():
    page = client.get("/", cookies={"lang": "en"}).text
    assert 'href="/projects"' in page                      # the start page decides: account or guest
    assert 'href="/login"' in page


def test_landing_renders_the_design_system_pieces():
    page = client.get("/", cookies={"lang": "en"}).text
    for marker in ('id="sk-workspace"', 'id="i-upload"', 'data-action="theme-toggle"', 'class="how"', 'class="features"'):
        assert marker in page
    assert "data-reveal" not in page      # no section is hidden until it scrolls into view


def test_login_page_offers_the_account_form_and_the_guest_choice():
    page = client.get("/login", cookies={"lang": "en"})
    assert page.status_code == 200
    assert 'action="/login"' in page.text and 'name="password"' in page.text
    assert 'action="/guest"' in page.text and "Continue as guest" in page.text


def test_signup_page_renders_and_links_back_to_sign_in():
    page = client.get("/signup", cookies={"lang": "en"})
    assert page.status_code == 200 and 'action="/signup"' in page.text and 'href="/login"' in page.text


def test_private_pages_send_anonymous_visitors_to_sign_in():
    response = client.get("/projects", follow_redirects=False)
    assert response.status_code in (302, 303) and response.headers["location"].startswith("/login")


def test_continuing_as_guest_requires_the_csrf_token():
    assert client.post("/guest").status_code == 403


def test_anonymous_header_shows_sign_in_and_sign_up():
    page = client.get("/", cookies={"lang": "en"}).text
    assert 'href="/login"' in page and 'href="/signup"' in page


def test_usernames_that_look_like_guest_accounts_cannot_be_registered():
    import pytest
    from pydantic import ValidationError

    from app.users.schemas import SignupForm

    with pytest.raises(ValidationError):
        SignupForm(username="Guest-abc123", password="longenough", password_confirm="longenough")
    assert SignupForm(username="Ali_Reza", password="longenough", password_confirm="longenough").username == "ali_reza"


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
