"""
=========================================================
Aloo Sahayak 2.0
Weather Card Component
=========================================================

Displays local weather and potato disease-risk information.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

from html import escape
from typing import Any

import streamlit as st

from services.api import APIError
from services.weather import get_weather
from utils.constants import SUPPORTED_FEATURES
from utils.helpers import render_html


# ==========================================================
# Weather Helpers
# ==========================================================

def _get_value(
    data: dict[str, Any],
    *keys: str,
    default=None,
):
    """Return the first populated weather value."""

    for key in keys:
        value = data.get(key)

        if value not in (None, "", [], {}):
            return value

    return default


def _format_temperature(value) -> str:
    """Format a temperature value."""

    if value is None:
        return "N/A"

    try:
        return f"{float(value):.1f}°C"
    except (TypeError, ValueError):
        return str(value)


def _format_percentage(value) -> str:
    """Format a percentage value."""

    if value is None:
        return "N/A"

    try:
        return f"{float(value):.0f}%"
    except (TypeError, ValueError):
        return str(value)


def _get_weather_icon(condition: str) -> str:
    """Return an icon for a weather condition."""

    condition = condition.lower()

    if "thunder" in condition or "storm" in condition:
        return "⛈️"

    if "rain" in condition or "drizzle" in condition:
        return "🌧️"

    if "cloud" in condition or "overcast" in condition:
        return "☁️"

    if "fog" in condition or "mist" in condition:
        return "🌫️"

    if "snow" in condition:
        return "❄️"

    if "sun" in condition or "clear" in condition:
        return "☀️"

    return "🌤️"


# ==========================================================
# Current Weather
# ==========================================================

def _render_current_weather(
    weather_data: dict[str, Any],
) -> None:
    """Render current weather measurements."""

    current = weather_data.get(
        "current",
        weather_data,
    )

    if not isinstance(current, dict):
        current = weather_data

    location = _get_value(
        weather_data,
        "location",
        "city",
        "place",
        default="Selected Location",
    )

    if isinstance(location, dict):
        location = _get_value(
            location,
            "name",
            "city",
            "display_name",
            default="Selected Location",
        )

    condition = str(
        _get_value(
            current,
            "condition",
            "description",
            "weather",
            default="Current weather",
        )
    )

    temperature = _get_value(
        current,
        "temperature",
        "temperature_c",
        "temp",
    )

    feels_like = _get_value(
        current,
        "feels_like",
        "feels_like_c",
    )

    humidity = _get_value(
        current,
        "humidity",
        "relative_humidity",
    )

    rainfall = _get_value(
        current,
        "rainfall",
        "precipitation",
        "precipitation_mm",
    )

    wind_speed = _get_value(
        current,
        "wind_speed",
        "wind_kph",
    )

    icon = _get_weather_icon(condition)

    render_html(
        f"""
        <div style="text-align:center; margin-bottom:1rem;">
            <div style="font-size:2.5rem;">
                {icon}
            </div>

            <div style="font-size:1.1rem; font-weight:700;">
                {escape(str(location))}
            </div>

            <div style="font-size:2rem; font-weight:700;">
                {_format_temperature(temperature)}
            </div>

            <div style="opacity:0.75;">
                {escape(condition.title())}
            </div>
        </div>
        """
    )

    humidity_column, rain_column, wind_column = st.columns(3)

    with humidity_column:
        st.metric(
            "Humidity",
            _format_percentage(humidity),
        )

    with rain_column:
        st.metric(
            "Rainfall",
            (
                f"{rainfall} mm"
                if rainfall is not None
                else "N/A"
            ),
        )

    with wind_column:
        st.metric(
            "Wind",
            (
                f"{wind_speed} km/h"
                if wind_speed is not None
                else "N/A"
            ),
        )

    if feels_like is not None:
        st.caption(
            f"Feels like "
            f"{_format_temperature(feels_like)}"
        )


# ==========================================================
# Disease Risk
# ==========================================================

def _render_disease_risk(
    weather_data: dict[str, Any],
) -> None:
    """Render weather-related crop disease risk."""

    risk = (
        weather_data.get("disease_risk")
        or weather_data.get("crop_risk")
        or weather_data.get("risk")
    )

    if not risk:
        return

    if isinstance(risk, str):
        risk = {
            "level": risk,
        }

    if not isinstance(risk, dict):
        return

    level = str(
        _get_value(
            risk,
            "level",
            "risk_level",
            default="Unknown",
        )
    ).title()

    message = _get_value(
        risk,
        "message",
        "description",
        "recommendation",
    )

    if level in {"High", "Critical", "Severe"}:
        st.error(f"🦠 Disease Risk: {level}")
    elif level in {"Medium", "Moderate"}:
        st.warning(f"🦠 Disease Risk: {level}")
    else:
        st.success(f"🦠 Disease Risk: {level}")

    if message:
        st.write(str(message))


# ==========================================================
# Forecast
# ==========================================================

def _render_forecast(
    weather_data: dict[str, Any],
) -> None:
    """Render a compact weather forecast."""

    forecast = weather_data.get("forecast", [])

    if isinstance(forecast, dict):
        forecast = forecast.get("days", [])

    if not isinstance(forecast, list) or not forecast:
        return

    st.markdown("#### Forecast")

    forecast_days = forecast[:5]
    columns = st.columns(len(forecast_days))

    for column, day in zip(
        columns,
        forecast_days,
    ):
        if not isinstance(day, dict):
            continue

        date_label = _get_value(
            day,
            "day",
            "date",
            "name",
            default="Day",
        )

        condition = str(
            _get_value(
                day,
                "condition",
                "description",
                "weather",
                default="",
            )
        )

        maximum = _get_value(
            day,
            "max_temperature",
            "max_temp",
            "temperature_max",
        )

        minimum = _get_value(
            day,
            "min_temperature",
            "min_temp",
            "temperature_min",
        )

        with column:
            st.markdown(f"**{date_label}**")
            st.write(_get_weather_icon(condition))

            st.caption(
                f"{_format_temperature(maximum)} / "
                f"{_format_temperature(minimum)}"
            )


# ==========================================================
# Weather Card
# ==========================================================

def render_weather_card(
    *,
    location: str | None = None,
    weather_data: dict[str, Any] | None = None,
    key: str = "weather_card",
    show_forecast: bool = True,
) -> dict[str, Any] | None:
    """Render weather and agricultural risk data."""

    with st.container(border=True):
        st.markdown("### 🌦️ Weather and Crop Risk")

        if not SUPPORTED_FEATURES.get(
            "weather",
            False,
        ):
            st.info(
                "Weather insights are currently coming soon."
            )
            return None

        selected_location = location

        if weather_data is None and not selected_location:
            selected_location = st.text_input(
                "Location",
                placeholder=(
                    "Enter village, district, or city"
                ),
                key=f"{key}_location",
            ).strip()

        if weather_data is None and not selected_location:
            st.info(
                "Enter a location to view current weather "
                "and crop-disease risk."
            )
            return None

        if weather_data is None:
            try:
                with st.spinner(
                    "Loading weather information..."
                ):
                    weather_data = get_weather(
                        location=selected_location,
                    )
            except (APIError, ValueError) as error:
                st.error(str(error))
                return None

        if not isinstance(weather_data, dict):
            st.error(
                "Weather information has an "
                "unsupported format."
            )
            return None

        _render_current_weather(weather_data)

        st.divider()

        _render_disease_risk(weather_data)

        if show_forecast:
            _render_forecast(weather_data)

    return weather_data