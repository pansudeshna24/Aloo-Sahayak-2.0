"""
Aloo Sahayak 2.0 — reusable HTTP service for the FastAPI backend.
Supports JSON, multipart uploads, JWT authentication and consistent errors.
"""
from typing import Any, Optional
import requests
from requests import Response

from utils.constants import API_TIMEOUT
from utils.helpers import build_api_url
from utils.session import get_access_token


class APIError(Exception):
    """Raised when a backend request fails."""
    def __init__(self, message: str, status_code: Optional[int] = None,
                 details: Any = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.details = details

    def __str__(self) -> str:
        return (f"{self.message} (status {self.status_code})"
                if self.status_code is not None else self.message)


def _extract_error_details(response: Response) -> Any:
    try:
        payload = response.json()
    except ValueError:
        return response.text.strip() or None
    if isinstance(payload, dict):
        return payload.get("detail") or payload.get("message") or payload.get("error") or payload
    return payload


def _raise_for_api_error(response: Response) -> None:
    if response.ok:
        return
    details = _extract_error_details(response)
    message = details if isinstance(details, str) else "The server could not complete the request."
    raise APIError(message, status_code=response.status_code, details=details)


def _build_headers(headers: Optional[dict[str, str]] = None,
                   authenticated: bool = True) -> dict[str, str]:
    result = {"Accept": "application/json"}
    if headers:
        result.update(headers)
    if authenticated:
        token = get_access_token()
        if token:
            result.setdefault("Authorization", f"Bearer {token}")
    return result


def _resolve_url(endpoint: str) -> str:
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise ValueError("A valid API endpoint is required.")
    endpoint = endpoint.strip()
    if endpoint.startswith(("http://", "https://")):
        return endpoint
    return build_api_url(endpoint)


def api_request(method: str, endpoint: str, *, authenticated: bool = True,
                timeout: int = API_TIMEOUT,
                headers: Optional[dict[str, str]] = None, **kwargs) -> Response:
    if not isinstance(method, str) or not method.strip():
        raise ValueError("A valid HTTP method is required.")
    request_headers = _build_headers(headers, authenticated)
    if kwargs.get("files") is not None:
        request_headers.pop("Content-Type", None)
    try:
        response = requests.request(
            method=method.upper(), url=_resolve_url(endpoint),
            headers=request_headers, timeout=timeout, **kwargs,
        )
    except requests.Timeout as exc:
        raise APIError("The server took too long to respond. Please try again.") from exc
    except requests.ConnectionError as exc:
        raise APIError("Unable to connect to the server. Check the backend connection.") from exc
    except requests.RequestException as exc:
        raise APIError("An unexpected network error occurred.") from exc
    _raise_for_api_error(response)
    return response


def api_get(endpoint: str, *, params: Optional[dict] = None,
            authenticated: bool = True, **kwargs) -> Response:
    return api_request("GET", endpoint, params=params,
                       authenticated=authenticated, **kwargs)


def api_post(endpoint: str, *, json_data: Any = None, data: Any = None,
             files: Any = None, authenticated: bool = True, **kwargs) -> Response:
    options = dict(kwargs)
    if json_data is not None:
        options["json"] = json_data
    if data is not None:
        options["data"] = data
    if files is not None:
        options["files"] = files
    return api_request("POST", endpoint, authenticated=authenticated, **options)


def api_put(endpoint: str, *, json_data: Any = None, data: Any = None,
            authenticated: bool = True, **kwargs) -> Response:
    options = dict(kwargs)
    if json_data is not None:
        options["json"] = json_data
    if data is not None:
        options["data"] = data
    return api_request("PUT", endpoint, authenticated=authenticated, **options)


def api_patch(endpoint: str, *, json_data: Any = None, data: Any = None,
              authenticated: bool = True, **kwargs) -> Response:
    options = dict(kwargs)
    if json_data is not None:
        options["json"] = json_data
    if data is not None:
        options["data"] = data
    return api_request("PATCH", endpoint, authenticated=authenticated, **options)


def api_delete(endpoint: str, *, params: Optional[dict] = None,
               json_data: Any = None, authenticated: bool = True, **kwargs) -> Response:
    options = dict(kwargs)
    if json_data is not None:
        options["json"] = json_data
    return api_request("DELETE", endpoint, params=params,
                       authenticated=authenticated, **options)


def get_response_data(response: Response) -> Any:
    if response.status_code == 204 or not response.content:
        return None
    try:
        return response.json()
    except ValueError as exc:
        raise APIError(
            "The server returned an invalid response.",
            status_code=response.status_code, details=response.text,
        ) from exc
