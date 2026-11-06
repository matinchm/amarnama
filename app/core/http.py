"""HTTP helpers shared by views."""

from fastapi import Request
from fastapi.responses import RedirectResponse, Response


def redirect(request: Request, url: str) -> Response:
    """Redirect that works for HTMX requests (HX-Redirect header) and plain form posts (303)."""
    if request.headers.get("HX-Request") == "true":
        return Response(status_code=204, headers={"HX-Redirect": url})
    return RedirectResponse(url, status_code=303)
