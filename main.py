"""
Aviation Operations Intelligence Agent

Enterprise-grade aviation weather briefing and operations intelligence.
Aggregates data from multiple free sources for comprehensive flight planning.

Features:
- Real-time METAR/TAF analysis with AI interpretation
- SIGMET/AIRMET hazard monitoring
- PIREP-based turbulence and icing reports
- NWS severe weather alerts
- Flight risk scoring (0-100)
- Route weather analysis
- Live aircraft tracking
- Radar imagery

Data Sources (ALL FREE, NO API KEY):
- AviationWeather.gov (NOAA)
- National Weather Service API
- OpenSky Network
- RainViewer (radar)
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from apify import Actor

from .api_clients import (
    FlightCategory,
    RiskLevel,
    CloudCover,
    fetch_aviation_data,
    calculate_risk_score,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

__all__ = [
    "decode_metar",
    "decode_taf",
    "generate_briefing",
    "analyze_with_ai",
    "main",
]


# =============================================================================
# Constants
# =============================================================================

# Display limits
MAX_TAF_PERIODS: int = 8
MAX_PIREPS_DISPLAY: int = 10
MAX_ALERTS_DISPLAY: int = 5
MAX_FORECAST_DAYS: int = 6
MAX_SIGMET_RAW_LENGTH: int = 200

# Weather thresholds
FOG_MIST_SPREAD_THRESHOLD: int = 3  # Temperature-dewpoint spread in Celsius
STRONG_GUST_THRESHOLD: int = 25  # Knots

# Visibility descriptions
VISIBILITY_EXCELLENT: float = 10.0
VISIBILITY_GOOD: float = 5.0
VISIBILITY_MARGINAL: float = 3.0

# Default values
DEFAULT_AIRPORTS: list[str] = ["KJFK"]
DEFAULT_MODULES: list[str] = [
    "metar", "taf", "pireps", "sigmets", "airmets",
    "alerts", "airport_info", "forecast",
]
DEFAULT_MODEL: str = "gemini/gemini-2.0-flash"

# Risk level emoji mapping
RISK_EMOJI: dict[str, str] = {
    "HIGH": "🔴",
    "MODERATE": "🟡",
    "LOW": "🟢",
    "MINIMAL": "✅",
}

# Alert severity emoji mapping
ALERT_SEVERITY_EMOJI: dict[str, str] = {
    "EXTREME": "🚨",
    "SEVERE": "⚠️",
    "MODERATE": "⚡",
}


# =============================================================================
# Helper Functions
# =============================================================================

def safe_float(value: Any, default: float = 0.0) -> float:
    """Safely convert value to float."""
    if value is None:
        return default
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def get_visibility_description(visibility: float) -> str:
    """Get human-readable visibility description."""
    if visibility >= VISIBILITY_EXCELLENT:
        return "excellent"
    elif visibility >= VISIBILITY_GOOD:
        return "good"
    elif visibility >= VISIBILITY_MARGINAL:
        return "marginal"
    return "poor"


def format_cloud_layer(cloud: dict[str, Any]) -> str | None:
    """Format a single cloud layer for display."""
    if not isinstance(cloud, dict):
        return None

    cover = cloud.get("cover", "")
    base = cloud.get("base", "")

    try:
        cloud_cover = CloudCover(cover)
        return f"{cloud_cover.description} at {base} ft"
    except ValueError:
        # Unknown cover type, use raw value
        if cover and base:
            return f"{cover} at {base} ft"
    return None


# =============================================================================
# METAR Decoder
# =============================================================================

def decode_metar(metar: dict[str, Any]) -> str:
    """
    Decode METAR to plain English summary.

    Args:
        metar: METAR observation dictionary

    Returns:
        Human-readable multi-line string describing weather conditions
    """
    parts: list[str] = []

    # Station identification
    station = metar.get("station_id", "Unknown")
    name = metar.get("name", "")
    parts.append(f"**{station}** ({name})" if name else f"**{station}**")

    # Flight category
    _add_flight_category(metar, parts)

    # Temperature and dewpoint
    _add_temperature_info(metar, parts)

    # Wind conditions
    _add_wind_info(metar, parts)

    # Visibility
    _add_visibility_info(metar, parts)

    # Cloud layers
    _add_cloud_info(metar, parts)

    # Weather phenomena
    weather = metar.get("weather", "")
    if weather:
        parts.append(f"Weather: {weather}")

    # Altimeter setting
    altimeter = metar.get("altimeter_inhg")
    if altimeter:
        parts.append(f"Altimeter: {altimeter} inHg")

    return "\n".join(parts)


def _add_flight_category(metar: dict[str, Any], parts: list[str]) -> None:
    """Add flight category description to parts."""
    cat_str = metar.get("flight_category", "")
    try:
        cat = FlightCategory(cat_str)
        parts.append(f"Conditions: {cat.value} ({cat.description})")
    except ValueError:
        if cat_str:
            parts.append(f"Conditions: {cat_str}")


def _add_temperature_info(metar: dict[str, Any], parts: list[str]) -> None:
    """Add temperature and dewpoint information to parts."""
    temp = metar.get("temp_c")
    dewpoint = metar.get("dewpoint_c")

    if temp is not None:
        temp_f = round(temp * 9 / 5 + 32)
        parts.append(f"Temperature: {temp}°C ({temp_f}°F)")

        if dewpoint is not None:
            spread = temp - dewpoint
            if spread <= FOG_MIST_SPREAD_THRESHOLD:
                parts.append(f"  ⚠️ Temp/dewpoint spread only {spread}°C - fog/mist possible")


def _add_wind_info(metar: dict[str, Any], parts: list[str]) -> None:
    """Add wind information to parts."""
    wind_dir = metar.get("wind_dir")
    wind_spd = metar.get("wind_speed_kt", 0)
    wind_gust = metar.get("wind_gust_kt")

    if wind_spd:
        wind_str = f"Wind: {wind_dir}° at {wind_spd} knots"
        if wind_gust:
            wind_str += f", gusting {wind_gust} knots"
            if safe_float(wind_gust) >= STRONG_GUST_THRESHOLD:
                wind_str += " ⚠️ Strong gusts"
        parts.append(wind_str)


def _add_visibility_info(metar: dict[str, Any], parts: list[str]) -> None:
    """Add visibility information to parts."""
    vis = metar.get("visibility_miles")
    if vis is None:
        return

    vis_num = safe_float(vis)
    description = get_visibility_description(vis_num)

    warning = " ⚠️" if description in ("marginal", "poor") else ""
    suffix = "+" if vis_num >= VISIBILITY_EXCELLENT else ""

    parts.append(f"Visibility: {vis}{suffix} statute miles ({description}){warning}")


def _add_cloud_info(metar: dict[str, Any], parts: list[str]) -> None:
    """Add cloud layer information to parts."""
    clouds = metar.get("clouds", [])
    if not clouds:
        return

    cloud_strs = []
    for cloud in clouds:
        formatted = format_cloud_layer(cloud)
        if formatted:
            cloud_strs.append(formatted)

    if cloud_strs:
        parts.append(f"Clouds: {', '.join(cloud_strs)}")


# =============================================================================
# TAF Decoder
# =============================================================================

def decode_taf(taf: dict[str, Any]) -> str:
    """
    Decode TAF to plain English summary.

    Args:
        taf: TAF forecast dictionary

    Returns:
        Human-readable multi-line string describing the forecast
    """
    parts: list[str] = []

    station = taf.get("station_id", "")
    valid_from = taf.get("valid_from", "")
    valid_to = taf.get("valid_to", "")

    parts.append(f"**{station} Terminal Aerodrome Forecast**")
    parts.append(f"Valid: {valid_from} to {valid_to}")

    periods = taf.get("forecast_periods", [])
    for period in periods[:MAX_TAF_PERIODS]:
        period_str = _format_taf_period(period)
        if period_str:
            parts.append(period_str)

    return "\n".join(parts)


def _format_taf_period(period: dict[str, Any]) -> str | None:
    """Format a single TAF forecast period."""
    if not isinstance(period, dict):
        return None

    time_from = period.get("timeFrom", "")
    time_to = period.get("timeTo", "")
    change = period.get("change", "FM")  # FM, TEMPO, BECMG, PROB

    period_parts = [f"\n{change} {time_from}-{time_to}:"]

    # Wind
    wind = period.get("wspd")
    wind_dir = period.get("wdir")
    if wind:
        period_parts.append(f" Wind {wind_dir}@{wind}kt")

    # Visibility
    vis = period.get("visib")
    if vis:
        period_parts.append(f", Vis {vis}sm")

    # Clouds
    clouds = period.get("clouds", [])
    if clouds:
        cloud_strs = []
        for c in clouds:
            if isinstance(c, dict):
                cover = c.get("cover", "")
                base = c.get("base", "")
                if cover and base:
                    cloud_strs.append(f"{cover}{base}")
        if cloud_strs:
            period_parts.append(f", {', '.join(cloud_strs)}")

    return "".join(period_parts)


# =============================================================================
# Briefing Generator
# =============================================================================

def generate_briefing(data: dict[str, Any]) -> str:
    """
    Generate a comprehensive flight briefing from collected data.

    Args:
        data: Aviation data dictionary with all weather and flight information

    Returns:
        Formatted markdown briefing text
    """
    briefing_parts: list[str] = []

    # Header
    _add_briefing_header(data, briefing_parts)

    # Risk Assessment
    _add_risk_assessment(data, briefing_parts)

    # Current Conditions (METARs)
    _add_metar_section(data, briefing_parts)

    # Terminal Forecasts (TAFs)
    _add_taf_section(data, briefing_parts)

    # Hazardous Weather
    _add_hazards_section(data, briefing_parts)

    # Pilot Reports
    _add_pireps_section(data, briefing_parts)

    # Weather Alerts
    _add_alerts_section(data, briefing_parts)

    # Extended Forecast
    _add_forecast_section(data, briefing_parts)

    # Traffic Summary
    _add_traffic_section(data, briefing_parts)

    # Data Sources footer
    _add_sources_footer(data, briefing_parts)

    return "\n".join(briefing_parts)


def _add_briefing_header(data: dict[str, Any], parts: list[str]) -> None:
    """Add briefing header section."""
    airports = ", ".join(data.get("airports", []))
    timestamp = data.get("timestamp", "")

    parts.append("# AVIATION WEATHER BRIEFING")
    parts.append(f"Airports: {airports}")
    parts.append(f"Generated: {timestamp}")
    parts.append("")


def _add_risk_assessment(data: dict[str, Any], parts: list[str]) -> None:
    """Add risk assessment section."""
    risk = data.get("risk_assessment", {})
    score = risk.get("score", 0)
    level = risk.get("level", "UNKNOWN")
    recommendation = risk.get("recommendation", "")

    risk_emoji = RISK_EMOJI.get(level, "⚪")

    parts.append("## FLIGHT RISK ASSESSMENT")
    parts.append(f"{risk_emoji} **{level}** (Score: {score}/100)")
    parts.append(f"{recommendation}")

    factors = risk.get("factors", [])
    if factors:
        parts.append("\nRisk Factors:")
        for factor in factors:
            parts.append(f"  - {factor}")
    parts.append("")


def _add_metar_section(data: dict[str, Any], parts: list[str]) -> None:
    """Add current conditions (METAR) section."""
    metars = data.get("metars", [])
    if not metars:
        return

    parts.append("## CURRENT CONDITIONS (METAR)")
    for metar in metars:
        parts.append(decode_metar(metar))
        parts.append(f"Raw: `{metar.get('raw_text', '')}`")
        parts.append("")


def _add_taf_section(data: dict[str, Any], parts: list[str]) -> None:
    """Add terminal forecast (TAF) section."""
    tafs = data.get("tafs", [])
    if not tafs:
        return

    parts.append("## TERMINAL FORECASTS (TAF)")
    for taf in tafs:
        parts.append(decode_taf(taf))
        parts.append(f"Raw: `{taf.get('raw_text', '')}`")
        parts.append("")


def _add_hazards_section(data: dict[str, Any], parts: list[str]) -> None:
    """Add hazardous weather section (SIGMETs and AIRMETs)."""
    sigmets = data.get("sigmets", [])
    airmets = data.get("airmets", [])

    if not sigmets and not airmets:
        return

    parts.append("## HAZARDOUS WEATHER")

    if sigmets:
        parts.append("\n### SIGMETs (Significant Weather)")
        for sig in sigmets:
            parts.append(f"⚠️ **{sig.get('hazard', 'Unknown')}**")
            parts.append(f"   Valid: {sig.get('valid_from', '')} to {sig.get('valid_to', '')}")

            fl = sig.get("flight_levels", {})
            if fl.get("base") or fl.get("top"):
                parts.append(f"   Altitudes: FL{fl.get('base', '???')} to FL{fl.get('top', '???')}")

            raw_text = sig.get("raw_text", "")
            if raw_text:
                parts.append(f"   Raw: `{raw_text[:MAX_SIGMET_RAW_LENGTH]}`")
            parts.append("")

    if airmets:
        parts.append("\n### AIRMETs")
        for air in airmets:
            parts.append(f"⚡ {air.get('hazard', 'Unknown')} - {air.get('severity', '')}")

    parts.append("")


def _add_pireps_section(data: dict[str, Any], parts: list[str]) -> None:
    """Add pilot reports (PIREPs) section."""
    pireps = data.get("pireps", [])
    if not pireps:
        return

    parts.append("## PILOT REPORTS (PIREPs)")
    for pirep in pireps[:MAX_PIREPS_DISPLAY]:
        alt = pirep.get("altitude_ft", "???")
        turb = pirep.get("turbulence", "")
        ice = pirep.get("icing", "")
        aircraft = pirep.get("aircraft_type", "Unknown aircraft")

        parts.append(f"• FL{alt}: {aircraft}")
        if turb:
            parts.append(f"  Turbulence: {turb}")
        if ice:
            icing_type = pirep.get("icing_type", "")
            parts.append(f"  Icing: {ice} ({icing_type})")
        parts.append(f"  Time: {pirep.get('observation_time', '')}")
    parts.append("")


def _add_alerts_section(data: dict[str, Any], parts: list[str]) -> None:
    """Add weather alerts section."""
    alerts = data.get("alerts", [])
    if not alerts:
        return

    parts.append("## WEATHER ALERTS")
    for alert in alerts[:MAX_ALERTS_DISPLAY]:
        severity = alert.get("severity", "").upper()
        sev_emoji = ALERT_SEVERITY_EMOJI.get(severity, "ℹ️")

        parts.append(f"{sev_emoji} **{alert.get('event', '')}**")
        parts.append(f"   {alert.get('headline', '')}")
        parts.append(f"   Expires: {alert.get('expires', '')}")
    parts.append("")


def _add_forecast_section(data: dict[str, Any], parts: list[str]) -> None:
    """Add extended forecast section."""
    forecasts = data.get("forecasts", [])
    if not forecasts:
        return

    parts.append("## EXTENDED FORECAST")
    for fc in forecasts:
        parts.append(f"\n### {fc.get('airport', 'Area')} 7-Day Outlook")

        periods = fc.get("periods", [])
        for period in periods[:MAX_FORECAST_DAYS]:
            name = period.get("name", "")
            short_forecast = period.get("short_forecast", "")
            temp = period.get("temperature", "")
            temp_unit = period.get("temperature_unit", "F")
            wind_speed = period.get("wind_speed", "")
            wind_dir = period.get("wind_direction", "")

            parts.append(f"**{name}**: {short_forecast}")
            parts.append(f"   Temp: {temp}°{temp_unit}, Wind: {wind_speed} {wind_dir}")
    parts.append("")


def _add_traffic_section(data: dict[str, Any], parts: list[str]) -> None:
    """Add traffic summary section."""
    flights = data.get("flights", [])
    if not flights:
        return

    arrivals = [f for f in flights if f.get("type") == "arrival"]
    departures = [f for f in flights if f.get("type") == "departure"]

    parts.append("## RECENT TRAFFIC")
    parts.append(f"Arrivals: {len(arrivals)} | Departures: {len(departures)}")
    parts.append("")


def _add_sources_footer(data: dict[str, Any], parts: list[str]) -> None:
    """Add data sources footer."""
    sources = data.get("sources_used", [])
    if sources:
        parts.append("---")
        unique_sources = sorted(set(sources))
        parts.append(f"*Data sources: {', '.join(unique_sources)}*")


# =============================================================================
# AI Analysis
# =============================================================================

@dataclass
class AIAnalysisResult:
    """Result from AI weather analysis."""
    analysis: str
    analyst: str
    model: str
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        if self.error:
            return {"error": self.error}
        return {
            "ai_analysis": self.analysis,
            "analyst": self.analyst,
            "model": self.model,
        }


async def analyze_with_ai(
    data: dict[str, Any],
    query: str,
    model_name: str,
) -> dict[str, Any]:
    """
    Use CrewAI to analyze aviation data.

    Args:
        data: Aviation data dictionary
        query: User's specific question or request
        model_name: LLM model identifier

    Returns:
        Dictionary with AI analysis or error
    """
    try:
        from crewai import Agent, Task, Crew, LLM

        llm = LLM(model=model_name)

        # Aviation weather analyst agent
        analyst = Agent(
            role="Aviation Weather Analyst",
            goal="Analyze aviation weather data and provide actionable flight planning advice",
            backstory="""You are an experienced aviation meteorologist and certified flight
            instructor with 20+ years experience. You specialize in interpreting METARs, TAFs,
            PIREPs, SIGMETs, and AIRMETs. You provide clear, actionable weather briefings that
            help pilots make safe go/no-go decisions. You understand the nuances of mountain
            obscuration, convective activity, icing conditions, and turbulence.""",
            llm=llm,
            verbose=False,
        )

        # Prepare data summaries
        metars_summary = _summarize_metars(data)
        tafs_summary = _summarize_tafs(data)
        sigmets_summary = _summarize_sigmets(data)
        pireps_summary = _summarize_pireps(data)
        risk = data.get("risk_assessment", {})

        task_description = f"""Analyze this aviation weather data and provide a comprehensive flight briefing.

User Query: {query}
Airports: {', '.join(data.get('airports', []))}

CURRENT CONDITIONS (METARs):
{metars_summary}

TERMINAL FORECASTS (TAFs):
{tafs_summary}

SIGNIFICANT WEATHER (SIGMETs):
{sigmets_summary}

PILOT REPORTS (PIREPs):
{pireps_summary}

CALCULATED RISK:
Score: {risk.get('score', 0)}/100 ({risk.get('level', 'Unknown')})
Factors: {', '.join(risk.get('factors', []))}

Provide:
1. Plain-language summary of current and forecast conditions
2. Key hazards and their impact on flight operations
3. Recommended flight altitudes to avoid weather
4. Go/No-Go recommendation with reasoning
5. Alternative airports or routing suggestions if applicable
6. Critical watch items during flight"""

        analysis_task = Task(
            description=task_description,
            expected_output="Comprehensive aviation weather briefing with actionable recommendations",
            agent=analyst,
        )

        crew = Crew(
            agents=[analyst],
            tasks=[analysis_task],
            verbose=False,
        )

        result = crew.kickoff()

        return AIAnalysisResult(
            analysis=str(result),
            analyst="Aviation Weather Analyst",
            model=model_name,
        ).to_dict()

    except ImportError as e:
        logger.error(f"CrewAI import error: {e}")
        return AIAnalysisResult(
            analysis="",
            analyst="",
            model=model_name,
            error=f"CrewAI not available: {e}",
        ).to_dict()
    except Exception as e:
        logger.error(f"AI analysis error: {e}")
        return AIAnalysisResult(
            analysis="",
            analyst="",
            model=model_name,
            error=str(e),
        ).to_dict()


def _summarize_metars(data: dict[str, Any]) -> str:
    """Create summary of METAR data for AI analysis."""
    metars = data.get("metars", [])
    if not metars:
        return "No METAR data available"

    lines = []
    for m in metars:
        station = m.get("station_id", "")
        category = m.get("flight_category", "")
        raw = m.get("raw_text", "")
        lines.append(f"{station}: {category} - {raw}")

    return "\n".join(lines)


def _summarize_tafs(data: dict[str, Any]) -> str:
    """Create summary of TAF data for AI analysis."""
    tafs = data.get("tafs", [])
    if not tafs:
        return "No TAF data available"

    lines = []
    for t in tafs:
        station = t.get("station_id", "")
        raw = t.get("raw_text", "")
        lines.append(f"{station}: {raw}")

    return "\n".join(lines)


def _summarize_sigmets(data: dict[str, Any]) -> str:
    """Create summary of SIGMET data for AI analysis."""
    sigmets = data.get("sigmets", [])
    if not sigmets:
        return "No active SIGMETs"

    lines = []
    for s in sigmets:
        hazard = s.get("hazard", "")
        raw = s.get("raw_text", "")[:150]
        lines.append(f"{hazard}: {raw}")

    return "\n".join(lines)


def _summarize_pireps(data: dict[str, Any]) -> str:
    """Create summary of PIREP data for AI analysis."""
    pireps = data.get("pireps", [])
    if not pireps:
        return "No recent PIREPs"

    lines = []
    for p in pireps[:MAX_PIREPS_DISPLAY]:
        alt = p.get("altitude_ft", "???")
        turb = p.get("turbulence", "None")
        ice = p.get("icing", "None")
        lines.append(f"FL{alt}: Turb={turb}, Ice={ice}")

    return "\n".join(lines)


# =============================================================================
# Main Entry Point
# =============================================================================

def _parse_airports(airports_input: str | list[str]) -> list[str]:
    """Parse and normalize airport input."""
    if isinstance(airports_input, str):
        return [a.strip().upper() for a in airports_input.split(",") if a.strip()]
    return [a.strip().upper() for a in airports_input if a.strip()]


def _configure_api_key(model_name: str, api_key: str) -> None:
    """Set the appropriate API key environment variable based on model."""
    if not api_key:
        return

    model_lower = model_name.lower()
    if "gemini" in model_lower:
        os.environ["GEMINI_API_KEY"] = api_key
    elif "gpt" in model_lower:
        os.environ["OPENAI_API_KEY"] = api_key
    elif "claude" in model_lower:
        os.environ["ANTHROPIC_API_KEY"] = api_key


def _has_api_key() -> bool:
    """Check if any AI API key is available."""
    return any([
        os.environ.get("OPENAI_API_KEY"),
        os.environ.get("GEMINI_API_KEY"),
        os.environ.get("ANTHROPIC_API_KEY"),
    ])


async def main() -> None:
    """Main entry point for Aviation Operations Intelligence Agent."""
    async with Actor:
        # Get input
        actor_input = await Actor.get_input() or {}

        # Parse input parameters
        airports = _parse_airports(actor_input.get("airports", DEFAULT_AIRPORTS))
        modules = actor_input.get("modules", DEFAULT_MODULES)
        include_traffic = actor_input.get("include_traffic", False)
        include_ai_analysis = actor_input.get("include_ai_analysis", True)
        model_name = actor_input.get("model_name", DEFAULT_MODEL)
        api_key = actor_input.get("api_key", "")
        route_bbox = actor_input.get("route_bbox")  # [min_lat, max_lat, min_lon, max_lon]

        Actor.log.info(f"Fetching aviation data for: {airports}")
        Actor.log.info(f"Modules: {modules}")

        # Configure API key
        _configure_api_key(model_name, api_key)
        has_api_key = _has_api_key()

        # Fetch all aviation data
        data = await fetch_aviation_data(
            airports=airports,
            modules=modules,
            route_bbox=tuple(route_bbox) if route_bbox else None,
            include_live_traffic=include_traffic,
            max_results=50,
        )

        Actor.log.info(f"Data collected from {len(data.get('sources_used', []))} sources")
        Actor.log.info(f"METARs: {len(data.get('metars', []))}, TAFs: {len(data.get('tafs', []))}")
        Actor.log.info(f"Risk Score: {data.get('risk_assessment', {}).get('score', 0)}/100")

        # Generate text briefing
        briefing = generate_briefing(data)

        # AI Analysis
        ai_analysis: dict[str, Any] = {}
        if include_ai_analysis and has_api_key:
            try:
                query = actor_input.get("query", f"Flight briefing for {', '.join(airports)}")
                ai_analysis = await analyze_with_ai(data, query, model_name)
                Actor.log.info("AI analysis completed")
            except Exception as e:
                Actor.log.warning(f"AI analysis failed: {e}")
        elif include_ai_analysis and not has_api_key:
            Actor.log.info("No API key provided. Returning data without AI analysis.")

        # Prepare output
        output: dict[str, Any] = {
            "airports": airports,
            "timestamp": data.get("timestamp"),
            "risk_assessment": data.get("risk_assessment", {}),
            "briefing_text": briefing,
            "metars": data.get("metars", []),
            "tafs": data.get("tafs", []),
            "sigmets": data.get("sigmets", []),
            "airmets": data.get("airmets", []),
            "pireps": data.get("pireps", []),
            "alerts": data.get("alerts", []),
            "airport_info": data.get("airport_info", []),
            "forecasts": data.get("forecasts", []),
            "flights": data.get("flights", []) if include_traffic else [],
            "live_traffic": data.get("live_traffic", []) if include_traffic else [],
            "radar": data.get("radar", {}),
            "ai_analysis": ai_analysis.get("ai_analysis", "") if ai_analysis else "",
            "sources_used": data.get("sources_used", []),
            "ai_enabled": bool(ai_analysis and "ai_analysis" in ai_analysis),
        }

        # Push to dataset
        await Actor.push_data(output)

        # Charge for usage (pay-per-event)
        try:
            await Actor.charge(
                event_name="aviation-briefing",
                count=len(airports),
            )
        except Exception:
            # Charging may not be available in all environments
            pass

        Actor.log.info(f"Aviation briefing complete for {len(airports)} airports")
        Actor.log.info(f"Risk Level: {data.get('risk_assessment', {}).get('level', 'Unknown')}")


if __name__ == "__main__":
    asyncio.run(main())
