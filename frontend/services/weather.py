"""
=========================================================
Aloo Sahayak 2.0
Weather Service
=========================================================

Handles weather-related communication with the FastAPI
backend. This module contains no Streamlit UI logic.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

from typing import Any

from services.api import (
    APIError,
    api_get,
    get_response_data,
)
from utils.constants import WEATHER_ENDPOINT


# ==========================================================
# Response Validation
# ==========================================================

def _parse_weather_response(response) -> dict[str, Any]:
    """Parse and validate a weather API response."""

    data = get_response_data(response)

    if not isinstance(data, dict):
        raise APIError(
            "The weather service returned an invalid response."
        )

    return data


# ==========================================================
# Location Validation
# ==========================================================

def _validate_coordinates(
    latitude: float | None,
    longitude: float | None,
) -> None:
    """Validate latitude and longitude values."""

    if latitude is None and longitude is None:
        return

    if latitude is None or longitude is None:
        raise ValueError(
            "Both latitude and longitude must be provided."
        )

    if not -90 <= latitude <= 90:
        raise ValueError(
            "Latitude must be between -90 and 90."
        )

    if not -180 <= longitude <= 180:
        raise ValueError(
            "Longitude must be between -180 and 180."
        )


# ==========================================================
# Current Weather
# ==========================================================

def get_weather(
    *,
    location: str | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    forecast_days: int = 5,
) -> dict[str, Any]:
    """
    Fetch current weather and forecast information.

    A location name or a latitude/longitude pair must be
    supplied.
    """

    clean_location = (
        location.strip()
        if isinstance(location, str)
        else ""
    )

    _validate_coordinates(
        latitude,
        longitude,
    )

    if not clean_location and latitude is None:
        raise ValueError(
            "A location or coordinate pair is required."
        )

    forecast_days = max(
        1,
        min(int(forecast_days), 10),
    )

    params: dict[str, Any] = {
        "forecast_days": forecast_days,
    }

    if clean_location:
        params["location"] = clean_location
    else:
        params["latitude"] = latitude
        params["longitude"] = longitude

    response = api_get(
        WEATHER_ENDPOINT,
        params=params,
        authenticated=True,
    )

    return _parse_weather_response(response)


# ==========================================================
# Disease Risk
# ==========================================================

def get_weather_risk(
    *,
    location: str | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
) -> dict[str, Any]:
    """
    Fetch weather information and return its agricultural
    disease-risk section.
    """

    weather_data = get_weather(
        location=location,
        latitude=latitude,
        longitude=longitude,
    )

    risk_data = (
        weather_data.get("disease_risk")
        or weather_data.get("crop_risk")
        or weather_data.get("risk")
        or {}
    )

    if isinstance(risk_data, dict):
        return risk_data

    return {
        "level": str(risk_data),
    }