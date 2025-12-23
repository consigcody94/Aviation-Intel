"""
Aviation Operations Intelligence API Clients

Free data sources (NO API KEY REQUIRED):
- AviationWeather.gov - METARs, TAFs, PIREPs, SIGMETs, AIRMETs
- NOAA National Weather Service - Forecasts, alerts, radar
- OpenSky Network - Live aircraft tracking
- FAA - Airport data, NOTAMs
- CheckWX - Backup METAR source
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Optional, TypeVar, Generic

import aiohttp

# Configure module logger
logger = logging.getLogger(__name__)

__all__ = [
    # Enums
    "FlightCategory",
    "RiskLevel",
    "HazardType",
    # Dataclasses
    "RiskAssessment",
    "APIError",
    # Exceptions
    "AviationAPIError",
    "AviationTimeoutError",
    "AviationValidationError",
    # Clients
    "BaseClient",
    "AviationWeatherClient",
    "NWSClient",
    "OpenSkyClient",
    "RadarClient",
    # Functions
    "assess_flight_category",
    "calculate_risk_score",
    "fetch_aviation_data",
    "validate_icao_code",
]


# =============================================================================
# Constants
# =============================================================================

# API Configuration
DEFAULT_TIMEOUT_SECONDS: int = 30
DEFAULT_METAR_HOURS: int = 2
DEFAULT_PIREP_AGE_HOURS: int = 2
DEFAULT_PIREP_DISTANCE_NM: int = 200
DEFAULT_FLIGHT_HISTORY_SECONDS: int = 7200  # 2 hours
MAX_AIRCRAFT_RESULTS: int = 100
MAX_FORECAST_PERIODS: int = 14  # 7 days
MAX_TAF_PERIODS: int = 8
MAX_RADAR_FRAMES: int = 6
MAX_PIREPS_DISPLAY: int = 10
MAX_ALERTS_DISPLAY: int = 5
MAX_AIRPORTS_FLIGHTS: int = 3
MAX_AIRPORTS_FORECAST: int = 2
MAX_RISK_FACTORS: int = 10

# Risk Score Thresholds
RISK_THRESHOLD_HIGH: int = 70
RISK_THRESHOLD_MODERATE: int = 40
RISK_THRESHOLD_LOW: int = 20

# Risk Score Values
RISK_SCORE_LIFR: int = 40
RISK_SCORE_IFR: int = 25
RISK_SCORE_MVFR: int = 10
RISK_SCORE_STRONG_WIND: int = 20
RISK_SCORE_MODERATE_WIND: int = 10
RISK_SCORE_CONVECTIVE: int = 35
RISK_SCORE_TURBULENCE: int = 20
RISK_SCORE_ICING: int = 25
RISK_SCORE_AIRMET: int = 10
RISK_SCORE_SEVERE_PIREP: int = 25
RISK_SCORE_MODERATE_PIREP: int = 15
RISK_SCORE_EXTREME_ALERT: int = 40
RISK_SCORE_SEVERE_ALERT: int = 30
RISK_SCORE_MODERATE_ALERT: int = 15

# Wind Thresholds (knots)
WIND_STRONG_THRESHOLD: int = 25
WIND_STRONG_GUST_THRESHOLD: int = 30
WIND_MODERATE_THRESHOLD: int = 15
WIND_MODERATE_GUST_THRESHOLD: int = 20

# Flight Category Thresholds
VFR_VISIBILITY_MIN: float = 5.0
VFR_CEILING_MIN: int = 3000
MVFR_VISIBILITY_MIN: float = 3.0
MVFR_CEILING_MIN: int = 1000
IFR_VISIBILITY_MIN: float = 1.0
IFR_CEILING_MIN: int = 500

# API Base URLs
AVIATION_WEATHER_BASE_URL: str = "https://aviationweather.gov/api/data"
NWS_BASE_URL: str = "https://api.weather.gov"
OPENSKY_BASE_URL: str = "https://opensky-network.org/api"
RAINVIEWER_URL: str = "https://api.rainviewer.com/public/weather-maps.json"

# User Agent
USER_AGENT: str = "AviationIntel/1.0 (contact@aviation-intel.com)"

# ICAO code validation pattern
ICAO_CODE_PATTERN: re.Pattern = re.compile(r"^[A-Z]{4}$")


# =============================================================================
# Enums
# =============================================================================

class FlightCategory(str, Enum):
    """Aviation flight category classifications."""
    VFR = "VFR"
    MVFR = "MVFR"
    IFR = "IFR"
    LIFR = "LIFR"

    @property
    def description(self) -> str:
        """Get human-readable description."""
        descriptions = {
            FlightCategory.VFR: "Visual Flight Rules - Good visibility",
            FlightCategory.MVFR: "Marginal VFR - Reduced visibility/ceiling",
            FlightCategory.IFR: "Instrument Flight Rules - Low visibility/ceiling",
            FlightCategory.LIFR: "Low IFR - Very low visibility/ceiling",
        }
        return descriptions[self]

    @property
    def risk_score(self) -> int:
        """Get associated risk score."""
        scores = {
            FlightCategory.VFR: 0,
            FlightCategory.MVFR: RISK_SCORE_MVFR,
            FlightCategory.IFR: RISK_SCORE_IFR,
            FlightCategory.LIFR: RISK_SCORE_LIFR,
        }
        return scores[self]


class RiskLevel(str, Enum):
    """Flight risk level classifications."""
    MINIMAL = "MINIMAL"
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"

    @property
    def recommendation(self) -> str:
        """Get standard recommendation for this risk level."""
        recommendations = {
            RiskLevel.MINIMAL: "Good flying conditions expected.",
            RiskLevel.LOW: "Generally favorable. Monitor conditions.",
            RiskLevel.MODERATE: "Exercise caution. Review all weather products carefully.",
            RiskLevel.HIGH: "Flight not recommended. Significant hazards present.",
        }
        return recommendations[self]

    @classmethod
    def from_score(cls, score: int) -> RiskLevel:
        """Determine risk level from numeric score."""
        if score >= RISK_THRESHOLD_HIGH:
            return cls.HIGH
        elif score >= RISK_THRESHOLD_MODERATE:
            return cls.MODERATE
        elif score >= RISK_THRESHOLD_LOW:
            return cls.LOW
        return cls.MINIMAL


class HazardType(str, Enum):
    """Weather hazard types."""
    CONVECTIVE = "CONVECTIVE"
    TURBULENCE = "TURB"
    ICING = "ICE"
    IFR = "IFR"
    VOLCANIC_ASH = "ASH"
    THUNDERSTORM = "TS"
    MOUNTAIN_OBSCURATION = "MTN_OBSC"


class CloudCover(str, Enum):
    """Cloud coverage types."""
    FEW = "FEW"
    SCATTERED = "SCT"
    BROKEN = "BKN"
    OVERCAST = "OVC"
    VERTICAL_VISIBILITY = "VV"

    @property
    def description(self) -> str:
        """Get human-readable description."""
        descriptions = {
            CloudCover.FEW: "Few",
            CloudCover.SCATTERED: "Scattered",
            CloudCover.BROKEN: "Broken",
            CloudCover.OVERCAST: "Overcast",
            CloudCover.VERTICAL_VISIBILITY: "Vertical Visibility",
        }
        return descriptions[self]


# =============================================================================
# Exceptions
# =============================================================================

class AviationAPIError(Exception):
    """Base exception for aviation API errors."""

    def __init__(self, message: str, source: str | None = None, status_code: int | None = None):
        self.source = source
        self.status_code = status_code
        super().__init__(message)


class AviationTimeoutError(AviationAPIError):
    """Raised when an API request times out."""
    pass


class AviationValidationError(AviationAPIError):
    """Raised when input validation fails."""
    pass


# =============================================================================
# Dataclasses
# =============================================================================

@dataclass
class APIError:
    """Structured API error response."""
    message: str
    source: str | None = None
    status_code: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "error": self.message,
            "source": self.source,
            "status_code": self.status_code,
        }


@dataclass
class RiskAssessment:
    """Flight risk assessment result."""
    score: int
    level: RiskLevel
    recommendation: str
    factors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "score": self.score,
            "level": self.level.value,
            "recommendation": self.recommendation,
            "factors": self.factors[:MAX_RISK_FACTORS],
        }

    @classmethod
    def from_score(cls, score: int, factors: list[str]) -> RiskAssessment:
        """Create assessment from score and factors."""
        capped_score = min(score, 100)
        level = RiskLevel.from_score(capped_score)
        return cls(
            score=capped_score,
            level=level,
            recommendation=level.recommendation,
            factors=factors,
        )


# =============================================================================
# Validation Functions
# =============================================================================

def validate_icao_code(code: str) -> str:
    """
    Validate and normalize an ICAO airport code.

    Args:
        code: Airport code to validate

    Returns:
        Normalized (uppercase) ICAO code

    Raises:
        AviationValidationError: If code is invalid
    """
    normalized = code.strip().upper()
    if not ICAO_CODE_PATTERN.match(normalized):
        raise AviationValidationError(
            f"Invalid ICAO code: '{code}'. Must be 4 uppercase letters.",
            source="validation"
        )
    return normalized


def validate_icao_codes(codes: list[str]) -> list[str]:
    """
    Validate and normalize a list of ICAO codes.

    Args:
        codes: List of airport codes

    Returns:
        List of validated, normalized codes
    """
    validated = []
    for code in codes:
        try:
            validated.append(validate_icao_code(code))
        except AviationValidationError as e:
            logger.warning(f"Skipping invalid ICAO code: {e}")
    return validated


def safe_float(value: Any, default: float = 0.0) -> float:
    """Safely convert value to float."""
    if value is None:
        return default
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def safe_int(value: Any, default: int = 0) -> int:
    """Safely convert value to int."""
    if value is None:
        return default
    try:
        return int(value)
    except (ValueError, TypeError):
        return default


def safe_timestamp(unix_ts: int | None) -> str:
    """Convert Unix timestamp to ISO format string safely."""
    if not unix_ts:
        return ""
    try:
        return datetime.fromtimestamp(unix_ts, tz=timezone.utc).isoformat()
    except (ValueError, OSError):
        return ""


# =============================================================================
# API Clients
# =============================================================================

class BaseClient:
    """Base API client with common functionality."""

    def __init__(self, session: aiohttp.ClientSession, timeout: int = DEFAULT_TIMEOUT_SECONDS):
        self.session = session
        self.timeout = aiohttp.ClientTimeout(total=timeout)

    async def _get(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any] | list[Any] | str:
        """
        Make a GET request with error handling.

        Args:
            url: URL to request
            params: Query parameters
            headers: HTTP headers

        Returns:
            Parsed response (JSON dict/list or text string)
        """
        try:
            async with self.session.get(
                url,
                params=params,
                headers=headers,
                timeout=self.timeout,
            ) as resp:
                if resp.status == 200:
                    content_type = resp.headers.get("content-type", "")
                    if "json" in content_type:
                        return await resp.json()
                    elif "xml" in content_type:
                        return {"xml": await resp.text()}
                    return await resp.text()

                logger.warning(f"HTTP {resp.status} from {url}")
                return APIError(
                    message=f"HTTP {resp.status}",
                    source=url,
                    status_code=resp.status,
                ).to_dict()

        except asyncio.TimeoutError:
            logger.error(f"Timeout requesting {url}")
            return APIError(message="Request timeout", source=url).to_dict()
        except aiohttp.ClientError as e:
            logger.error(f"Client error requesting {url}: {e}")
            return APIError(message=str(e), source=url).to_dict()
        except Exception as e:
            logger.error(f"Unexpected error requesting {url}: {e}")
            return APIError(message=str(e), source=url).to_dict()


class AviationWeatherClient(BaseClient):
    """
    AviationWeather.gov API - Official NOAA aviation weather data.

    Provides METARs, TAFs, PIREPs, SIGMETs, AIRMETs, and more.
    100% FREE, NO API KEY REQUIRED.

    Documentation: https://aviationweather.gov/data/api/
    """

    BASE_URL = AVIATION_WEATHER_BASE_URL

    async def get_metar(
        self,
        stations: list[str],
        hours: int = DEFAULT_METAR_HOURS,
    ) -> list[dict[str, Any]]:
        """
        Get METAR observations for airports.

        Args:
            stations: List of ICAO airport codes (e.g., ['KJFK', 'KLAX'])
            hours: Hours of historical data (default 2)

        Returns:
            List of METAR observation dictionaries
        """
        if not stations:
            return []

        params = {
            "ids": ",".join(stations),
            "format": "json",
            "hours": hours,
            "taf": "false",
        }

        result = await self._get(f"{self.BASE_URL}/metar", params=params)

        if isinstance(result, list):
            return [self._parse_metar(m) for m in result]
        return []

    def _parse_metar(self, m: dict[str, Any]) -> dict[str, Any]:
        """Parse raw METAR response into structured format."""
        station_id = m.get("icaoId", "")
        return {
            "source": "aviationweather_metar",
            "source_name": "AviationWeather.gov METAR",
            "type": "metar",
            "station_id": station_id,
            "observation_time": m.get("obsTime", ""),
            "raw_text": m.get("rawOb", ""),
            "temp_c": m.get("temp"),
            "dewpoint_c": m.get("dewp"),
            "wind_dir": m.get("wdir"),
            "wind_speed_kt": m.get("wspd"),
            "wind_gust_kt": m.get("wgst"),
            "visibility_miles": m.get("visib"),
            "altimeter_inhg": m.get("altim"),
            "flight_category": m.get("fltcat", ""),
            "clouds": m.get("clouds", []),
            "weather": m.get("wxString", ""),
            "latitude": m.get("lat"),
            "longitude": m.get("lon"),
            "elevation_m": m.get("elev"),
            "name": m.get("name", ""),
            "url": f"https://aviationweather.gov/metar/data?ids={station_id}",
        }

    async def get_taf(self, stations: list[str]) -> list[dict[str, Any]]:
        """
        Get Terminal Aerodrome Forecasts (TAF) for airports.

        TAFs provide 24-30 hour forecasts for airports.

        Args:
            stations: List of ICAO airport codes

        Returns:
            List of TAF forecast dictionaries
        """
        if not stations:
            return []

        params = {
            "ids": ",".join(stations),
            "format": "json",
        }

        result = await self._get(f"{self.BASE_URL}/taf", params=params)

        if isinstance(result, list):
            return [self._parse_taf(t) for t in result]
        return []

    def _parse_taf(self, t: dict[str, Any]) -> dict[str, Any]:
        """Parse raw TAF response into structured format."""
        station_id = t.get("icaoId", "")
        return {
            "source": "aviationweather_taf",
            "source_name": "AviationWeather.gov TAF",
            "type": "taf",
            "station_id": station_id,
            "issue_time": t.get("issueTime", ""),
            "valid_from": t.get("validTimeFrom", ""),
            "valid_to": t.get("validTimeTo", ""),
            "raw_text": t.get("rawTAF", ""),
            "forecast_periods": t.get("fcsts", []),
            "latitude": t.get("lat"),
            "longitude": t.get("lon"),
            "name": t.get("name", ""),
            "url": f"https://aviationweather.gov/taf/data?ids={station_id}",
        }

    async def get_pireps(
        self,
        stations: list[str] | None = None,
        distance_nm: int = DEFAULT_PIREP_DISTANCE_NM,
    ) -> list[dict[str, Any]]:
        """
        Get Pilot Reports (PIREPs) - real reports from pilots in flight.

        Critical for icing, turbulence, and weather conditions aloft.

        Args:
            stations: Optional list of ICAO codes to filter by
            distance_nm: Search radius in nautical miles

        Returns:
            List of PIREP dictionaries
        """
        params: dict[str, Any] = {
            "format": "json",
            "age": DEFAULT_PIREP_AGE_HOURS,
        }

        if stations:
            params["ids"] = ",".join(stations)
            params["distance"] = distance_nm

        result = await self._get(f"{self.BASE_URL}/pirep", params=params)

        if isinstance(result, list):
            return [self._parse_pirep(p) for p in result]
        return []

    def _parse_pirep(self, p: dict[str, Any]) -> dict[str, Any]:
        """Parse raw PIREP response into structured format."""
        return {
            "source": "aviationweather_pirep",
            "source_name": "AviationWeather.gov PIREP",
            "type": "pirep",
            "report_type": p.get("reportType", ""),
            "observation_time": p.get("obsTime", ""),
            "raw_text": p.get("rawOb", ""),
            "latitude": p.get("lat"),
            "longitude": p.get("lon"),
            "altitude_ft": p.get("altFt"),
            "aircraft_type": p.get("acType", ""),
            "turbulence": p.get("tbInt", ""),
            "icing": p.get("icInt", ""),
            "icing_type": p.get("icType", ""),
            "sky_condition": p.get("skyCondition", ""),
            "visibility_miles": p.get("visib"),
            "weather": p.get("wxString", ""),
            "url": "https://aviationweather.gov/data/pirep/",
        }

    async def get_sigmets(self, hazard_type: str | None = None) -> list[dict[str, Any]]:
        """
        Get SIGMETs (Significant Meteorological Information).

        Warnings for severe weather: thunderstorms, turbulence, icing, volcanic ash.

        Args:
            hazard_type: Optional filter (CONVECTIVE, TURB, ICE, IFR, ASH, etc.)

        Returns:
            List of SIGMET dictionaries
        """
        params: dict[str, Any] = {"format": "json"}
        if hazard_type:
            params["hazard"] = hazard_type

        result = await self._get(f"{self.BASE_URL}/isigmet", params=params)

        if isinstance(result, list):
            return [self._parse_sigmet(s) for s in result]
        return []

    def _parse_sigmet(self, s: dict[str, Any]) -> dict[str, Any]:
        """Parse raw SIGMET response into structured format."""
        return {
            "source": "aviationweather_sigmet",
            "source_name": "AviationWeather.gov SIGMET",
            "type": "sigmet",
            "sigmet_id": s.get("id", ""),
            "hazard": s.get("hazard", ""),
            "severity": s.get("severity", ""),
            "valid_from": s.get("validTimeFrom", ""),
            "valid_to": s.get("validTimeTo", ""),
            "flight_levels": {
                "base": s.get("base"),
                "top": s.get("top"),
            },
            "area": s.get("coords", []),
            "raw_text": s.get("rawSigmet", ""),
            "qualifier": s.get("qualifier", ""),
            "url": "https://aviationweather.gov/data/sigmet/",
        }

    async def get_airmets(self) -> list[dict[str, Any]]:
        """
        Get AIRMETs (Airmen's Meteorological Information).

        Less severe than SIGMETs but still important: IFR, mountain obscuration,
        turbulence, icing.

        Returns:
            List of AIRMET dictionaries
        """
        params = {"format": "json"}
        result = await self._get(f"{self.BASE_URL}/gairmet", params=params)

        if isinstance(result, list):
            return [self._parse_airmet(a) for a in result]
        return []

    def _parse_airmet(self, a: dict[str, Any]) -> dict[str, Any]:
        """Parse raw AIRMET response into structured format."""
        return {
            "source": "aviationweather_airmet",
            "source_name": "AviationWeather.gov AIRMET",
            "type": "airmet",
            "hazard": a.get("hazard", ""),
            "severity": a.get("severity", ""),
            "valid_from": a.get("validTime", ""),
            "valid_to": a.get("validTimeTo", ""),
            "area": a.get("coords", []),
            "flight_levels": {
                "base": a.get("base"),
                "top": a.get("top"),
            },
            "forecast_type": a.get("forecastType", ""),
            "product": a.get("product", ""),
            "url": "https://aviationweather.gov/data/gairmet/",
        }

    async def get_airport_info(self, stations: list[str]) -> list[dict[str, Any]]:
        """
        Get airport/station information.

        Args:
            stations: List of ICAO airport codes

        Returns:
            List of airport information dictionaries
        """
        if not stations:
            return []

        params = {
            "ids": ",".join(stations),
            "format": "json",
        }

        result = await self._get(f"{self.BASE_URL}/stationinfo", params=params)

        if isinstance(result, list):
            return [self._parse_airport_info(s) for s in result]
        return []

    def _parse_airport_info(self, s: dict[str, Any]) -> dict[str, Any]:
        """Parse raw airport info response into structured format."""
        station_id = s.get("icaoId", "")
        return {
            "source": "aviationweather_station",
            "source_name": "AviationWeather.gov Station",
            "type": "airport_info",
            "station_id": station_id,
            "iata_id": s.get("iataId", ""),
            "name": s.get("name", ""),
            "state": s.get("state", ""),
            "country": s.get("country", ""),
            "latitude": s.get("lat"),
            "longitude": s.get("lon"),
            "elevation_m": s.get("elev"),
            "has_metar": s.get("metar", False),
            "has_taf": s.get("taf", False),
            "url": f"https://aviationweather.gov/metar/data?ids={station_id}",
        }


class NWSClient(BaseClient):
    """
    National Weather Service API - Detailed forecasts and alerts.

    100% FREE, NO API KEY REQUIRED.

    Documentation: https://www.weather.gov/documentation/services-web-api
    """

    BASE_URL = NWS_BASE_URL

    def _get_headers(self) -> dict[str, str]:
        """Get required headers for NWS API."""
        return {"User-Agent": USER_AGENT}

    async def get_alerts_by_area(
        self,
        state: str | None = None,
        zone: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Get active weather alerts for an area.

        Args:
            state: Two-letter state code (e.g., 'NY')
            zone: NWS zone code

        Returns:
            List of weather alert dictionaries
        """
        params: dict[str, str] = {
            "status": "actual",
            "message_type": "alert",
        }
        if state:
            params["area"] = state
        if zone:
            params["zone"] = zone

        result = await self._get(
            f"{self.BASE_URL}/alerts/active",
            params=params,
            headers=self._get_headers(),
        )

        if isinstance(result, dict) and "features" in result:
            return [self._parse_alert(f) for f in result.get("features", [])]
        return []

    def _parse_alert(self, f: dict[str, Any]) -> dict[str, Any]:
        """Parse raw NWS alert into structured format."""
        props = f.get("properties", {})
        return {
            "source": "nws_alerts",
            "source_name": "NWS Weather Alerts",
            "type": "weather_alert",
            "alert_id": f.get("id", ""),
            "event": props.get("event", ""),
            "severity": props.get("severity", ""),
            "certainty": props.get("certainty", ""),
            "urgency": props.get("urgency", ""),
            "headline": props.get("headline", ""),
            "description": props.get("description", ""),
            "instruction": props.get("instruction", ""),
            "effective": props.get("effective", ""),
            "expires": props.get("expires", ""),
            "area_desc": props.get("areaDesc", ""),
            "sender": props.get("senderName", ""),
            "url": props.get("@id", ""),
        }

    async def get_forecast_by_point(self, lat: float, lon: float) -> dict[str, Any]:
        """
        Get 7-day forecast for a specific point.

        Args:
            lat: Latitude
            lon: Longitude

        Returns:
            Forecast dictionary with periods
        """
        headers = self._get_headers()

        # First get the grid point
        point_result = await self._get(
            f"{self.BASE_URL}/points/{lat},{lon}",
            headers=headers,
        )

        if not isinstance(point_result, dict) or "properties" not in point_result:
            return {}

        forecast_url = point_result["properties"].get("forecast", "")
        if not forecast_url:
            return {}

        forecast_result = await self._get(forecast_url, headers=headers)

        if not isinstance(forecast_result, dict) or "properties" not in forecast_result:
            return {}

        props = forecast_result["properties"]
        periods = props.get("periods", [])

        return {
            "source": "nws_forecast",
            "source_name": "NWS 7-Day Forecast",
            "type": "forecast",
            "location": f"{lat}, {lon}",
            "generated_at": props.get("generatedAt", ""),
            "periods": [self._parse_forecast_period(p) for p in periods[:MAX_FORECAST_PERIODS]],
            "url": forecast_url,
        }

    def _parse_forecast_period(self, p: dict[str, Any]) -> dict[str, Any]:
        """Parse a single forecast period."""
        precip = p.get("probabilityOfPrecipitation", {})
        return {
            "name": p.get("name", ""),
            "start_time": p.get("startTime", ""),
            "end_time": p.get("endTime", ""),
            "temperature": p.get("temperature"),
            "temperature_unit": p.get("temperatureUnit", ""),
            "wind_speed": p.get("windSpeed", ""),
            "wind_direction": p.get("windDirection", ""),
            "short_forecast": p.get("shortForecast", ""),
            "detailed_forecast": p.get("detailedForecast", ""),
            "probability_of_precipitation": precip.get("value") if precip else None,
        }


class OpenSkyClient(BaseClient):
    """
    OpenSky Network API - Live aircraft tracking.

    FREE for non-commercial use, NO API KEY REQUIRED.

    Documentation: https://openskynetwork.github.io/opensky-api/
    """

    BASE_URL = OPENSKY_BASE_URL

    async def get_flights_by_airport(
        self,
        airport_icao: str,
        begin: int | None = None,
        end: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Get arrivals/departures for an airport.

        Args:
            airport_icao: ICAO airport code
            begin: Start time as Unix timestamp
            end: End time as Unix timestamp

        Returns:
            Combined list of arrival and departure dictionaries
        """
        now = int(datetime.now(tz=timezone.utc).timestamp())
        if not begin:
            begin = now - DEFAULT_FLIGHT_HISTORY_SECONDS
        if not end:
            end = now

        arrivals, departures = await asyncio.gather(
            self._get_arrivals(airport_icao, begin, end),
            self._get_departures(airport_icao, begin, end),
        )

        return arrivals + departures

    async def _get_arrivals(
        self,
        airport: str,
        begin: int,
        end: int,
    ) -> list[dict[str, Any]]:
        """Get arrivals at an airport."""
        params = {"airport": airport, "begin": begin, "end": end}
        result = await self._get(f"{self.BASE_URL}/flights/arrival", params=params)

        if isinstance(result, list):
            return [self._parse_flight(f, "arrival", airport) for f in result]
        return []

    async def _get_departures(
        self,
        airport: str,
        begin: int,
        end: int,
    ) -> list[dict[str, Any]]:
        """Get departures from an airport."""
        params = {"airport": airport, "begin": begin, "end": end}
        result = await self._get(f"{self.BASE_URL}/flights/departure", params=params)

        if isinstance(result, list):
            return [self._parse_flight(f, "departure", airport) for f in result]
        return []

    def _parse_flight(
        self,
        f: dict[str, Any],
        flight_type: str,
        airport: str,
    ) -> dict[str, Any]:
        """Parse a flight record."""
        icao24 = f.get("icao24", "")
        callsign = f.get("callsign", "")

        return {
            "source": f"opensky_{flight_type}s",
            "source_name": "OpenSky Network",
            "type": flight_type,
            "icao24": icao24,
            "callsign": callsign.strip() if callsign else "",
            "departure_airport": airport if flight_type == "departure" else f.get("estDepartureAirport", ""),
            "arrival_airport": airport if flight_type == "arrival" else f.get("estArrivalAirport", ""),
            "first_seen": safe_timestamp(f.get("firstSeen")),
            "last_seen": safe_timestamp(f.get("lastSeen")),
            "url": f"https://opensky-network.org/aircraft-profile?icao24={icao24}",
        }

    async def get_states(
        self,
        bbox: tuple[float, float, float, float] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Get current state vectors (live aircraft positions).

        Args:
            bbox: Bounding box (min_lat, max_lat, min_lon, max_lon)

        Returns:
            List of aircraft position dictionaries
        """
        params: dict[str, Any] = {}
        if bbox:
            params["lamin"] = bbox[0]
            params["lamax"] = bbox[1]
            params["lomin"] = bbox[2]
            params["lomax"] = bbox[3]

        result = await self._get(f"{self.BASE_URL}/states/all", params=params)

        if isinstance(result, dict) and "states" in result:
            states = result.get("states", []) or []
            return [self._parse_state(s) for s in states[:MAX_AIRCRAFT_RESULTS]]
        return []

    def _parse_state(self, s: list[Any]) -> dict[str, Any]:
        """Parse an aircraft state vector."""
        icao24 = s[0] if len(s) > 0 else ""
        callsign = s[1].strip() if len(s) > 1 and s[1] else ""

        return {
            "source": "opensky_live",
            "source_name": "OpenSky Network Live",
            "type": "aircraft_position",
            "icao24": icao24,
            "callsign": callsign,
            "origin_country": s[2] if len(s) > 2 else "",
            "longitude": s[5] if len(s) > 5 else None,
            "latitude": s[6] if len(s) > 6 else None,
            "altitude_m": s[7] if len(s) > 7 else None,
            "on_ground": s[8] if len(s) > 8 else None,
            "velocity_ms": s[9] if len(s) > 9 else None,
            "heading": s[10] if len(s) > 10 else None,
            "vertical_rate": s[11] if len(s) > 11 else None,
            "squawk": s[14] if len(s) > 14 else None,
            "url": f"https://opensky-network.org/aircraft-profile?icao24={icao24}",
        }


class RadarClient(BaseClient):
    """
    RainViewer API - Radar imagery.

    FREE, NO API KEY REQUIRED.

    Documentation: https://www.rainviewer.com/api.html
    """

    async def get_radar_images(self) -> dict[str, Any]:
        """
        Get current radar imagery URLs.

        Returns:
            Dictionary with radar image paths and metadata
        """
        result = await self._get(RAINVIEWER_URL)

        if not isinstance(result, dict):
            return {}

        radar = result.get("radar", {})
        past = radar.get("past", [])
        nowcast = radar.get("nowcast", [])

        return {
            "source": "rainviewer",
            "source_name": "RainViewer Radar",
            "type": "radar_imagery",
            "host": result.get("host", ""),
            "generated": result.get("generated", ""),
            "past_images": [
                {
                    "time": safe_timestamp(p.get("time")),
                    "path": p.get("path", ""),
                }
                for p in past[-MAX_RADAR_FRAMES:]
            ],
            "forecast_images": [
                {
                    "time": safe_timestamp(n.get("time")),
                    "path": n.get("path", ""),
                }
                for n in nowcast[:MAX_RADAR_FRAMES]
            ],
            "url": "https://www.rainviewer.com/",
        }


# =============================================================================
# Flight Category Assessment
# =============================================================================

def assess_flight_category(metar: dict[str, Any]) -> FlightCategory:
    """
    Assess VFR/MVFR/IFR/LIFR from METAR data.

    Criteria:
    - VFR: Ceiling > 3000 AGL AND visibility > 5 SM
    - MVFR: Ceiling 1000-3000 AGL OR visibility 3-5 SM
    - IFR: Ceiling 500-1000 AGL OR visibility 1-3 SM
    - LIFR: Ceiling < 500 AGL OR visibility < 1 SM

    Args:
        metar: METAR observation dictionary

    Returns:
        FlightCategory enum value
    """
    visibility = metar.get("visibility_miles")
    clouds = metar.get("clouds", [])

    # Find ceiling (BKN, OVC, or VV)
    ceiling: int | None = None
    ceiling_covers = {CloudCover.BROKEN.value, CloudCover.OVERCAST.value, CloudCover.VERTICAL_VISIBILITY.value}

    for cloud in clouds:
        if isinstance(cloud, dict):
            cover = cloud.get("cover", "")
            if cover in ceiling_covers:
                ceiling = cloud.get("base")
                break

    # Check LIFR conditions first (most restrictive)
    if visibility is not None and safe_float(visibility) < IFR_VISIBILITY_MIN:
        return FlightCategory.LIFR
    if ceiling is not None and ceiling < IFR_CEILING_MIN:
        return FlightCategory.LIFR

    # Check IFR conditions
    if visibility is not None and safe_float(visibility) < MVFR_VISIBILITY_MIN:
        return FlightCategory.IFR
    if ceiling is not None and ceiling < MVFR_CEILING_MIN:
        return FlightCategory.IFR

    # Check MVFR conditions
    if visibility is not None and safe_float(visibility) < VFR_VISIBILITY_MIN:
        return FlightCategory.MVFR
    if ceiling is not None and ceiling < VFR_CEILING_MIN:
        return FlightCategory.MVFR

    return FlightCategory.VFR


# =============================================================================
# Risk Assessment
# =============================================================================

def calculate_risk_score(data: dict[str, Any]) -> dict[str, Any]:
    """
    Calculate flight risk score based on weather data.

    Analyzes METARs, TAFs, SIGMETs, AIRMETs, PIREPs, and NWS alerts
    to compute a comprehensive risk score from 0-100.

    Args:
        data: Aviation data dictionary with weather observations

    Returns:
        Risk assessment dictionary with score, level, recommendation, and factors
    """
    score = 0
    factors: list[str] = []

    # Extract data components
    metars = data.get("metars", [])
    sigmets = data.get("sigmets", [])
    airmets = data.get("airmets", [])
    pireps = data.get("pireps", [])
    alerts = data.get("alerts", [])

    # Assess flight categories from METARs
    score, factors = _assess_metar_risks(metars, score, factors)

    # Assess wind conditions
    score, factors = _assess_wind_risks(metars, score, factors)

    # Assess SIGMETs
    score, factors = _assess_sigmet_risks(sigmets, score, factors)

    # Assess AIRMETs
    score, factors = _assess_airmet_risks(airmets, score, factors)

    # Assess PIREPs
    score, factors = _assess_pirep_risks(pireps, score, factors)

    # Assess NWS alerts
    score, factors = _assess_alert_risks(alerts, score, factors)

    # Create and return assessment
    assessment = RiskAssessment.from_score(score, factors)
    return assessment.to_dict()


def _assess_metar_risks(
    metars: list[dict[str, Any]],
    score: int,
    factors: list[str],
) -> tuple[int, list[str]]:
    """Assess risks from METAR flight categories."""
    for metar in metars:
        cat_str = metar.get("flight_category", "VFR")
        station = metar.get("station_id", "Unknown")

        try:
            cat = FlightCategory(cat_str)
            if cat.risk_score > 0:
                score += cat.risk_score
                factors.append(f"{cat.value} conditions at {station}")
        except ValueError:
            # Unknown category, skip
            pass

    return score, factors


def _assess_wind_risks(
    metars: list[dict[str, Any]],
    score: int,
    factors: list[str],
) -> tuple[int, list[str]]:
    """Assess risks from wind conditions."""
    for metar in metars:
        wind = safe_int(metar.get("wind_speed_kt"))
        gust = safe_int(metar.get("wind_gust_kt"))
        station = metar.get("station_id", "Unknown")

        if gust > WIND_STRONG_GUST_THRESHOLD or wind > WIND_STRONG_THRESHOLD:
            score += RISK_SCORE_STRONG_WIND
            factors.append(f"Strong winds/gusts at {station}: {wind}G{gust}kt")
        elif gust > WIND_MODERATE_GUST_THRESHOLD or wind > WIND_MODERATE_THRESHOLD:
            score += RISK_SCORE_MODERATE_WIND
            factors.append(f"Moderate winds at {station}: {wind}G{gust}kt")

    return score, factors


def _assess_sigmet_risks(
    sigmets: list[dict[str, Any]],
    score: int,
    factors: list[str],
) -> tuple[int, list[str]]:
    """Assess risks from SIGMETs."""
    for sigmet in sigmets:
        hazard = sigmet.get("hazard", "").upper()

        if "CONVECTIVE" in hazard or "TS" in hazard:
            score += RISK_SCORE_CONVECTIVE
            factors.append(f"Convective SIGMET active: {hazard}")
        elif "TURB" in hazard:
            score += RISK_SCORE_TURBULENCE
            factors.append(f"Turbulence SIGMET: {hazard}")
        elif "ICE" in hazard:
            score += RISK_SCORE_ICING
            factors.append(f"Icing SIGMET: {hazard}")

    return score, factors


def _assess_airmet_risks(
    airmets: list[dict[str, Any]],
    score: int,
    factors: list[str],
) -> tuple[int, list[str]]:
    """Assess risks from AIRMETs."""
    for airmet in airmets:
        hazard = airmet.get("hazard", "")
        if hazard:
            score += RISK_SCORE_AIRMET
            factors.append(f"AIRMET for {hazard}")

    return score, factors


def _assess_pirep_risks(
    pireps: list[dict[str, Any]],
    score: int,
    factors: list[str],
) -> tuple[int, list[str]]:
    """Assess risks from PIREPs."""
    for pirep in pireps:
        turb = str(pirep.get("turbulence", "")).upper()
        ice = str(pirep.get("icing", "")).upper()

        if "SEV" in turb or "SEV" in ice:
            score += RISK_SCORE_SEVERE_PIREP
            factors.append(f"Severe turbulence/icing reported: {turb} {ice}".strip())
        elif "MOD" in turb or "MOD" in ice:
            score += RISK_SCORE_MODERATE_PIREP
            factors.append("Moderate turbulence/icing reported")

    return score, factors


def _assess_alert_risks(
    alerts: list[dict[str, Any]],
    score: int,
    factors: list[str],
) -> tuple[int, list[str]]:
    """Assess risks from NWS alerts."""
    for alert in alerts:
        severity = alert.get("severity", "").lower()
        event = alert.get("event", "")

        if severity == "extreme":
            score += RISK_SCORE_EXTREME_ALERT
            factors.append(f"Extreme weather alert: {event}")
        elif severity == "severe":
            score += RISK_SCORE_SEVERE_ALERT
            factors.append(f"Severe weather alert: {event}")
        elif severity == "moderate":
            score += RISK_SCORE_MODERATE_ALERT
            factors.append(f"Weather alert: {event}")

    return score, factors


# =============================================================================
# Main Data Fetching Function
# =============================================================================

async def fetch_aviation_data(
    airports: list[str],
    modules: list[str],
    route_bbox: tuple[float, float, float, float] | None = None,
    include_live_traffic: bool = False,
    max_results: int = 50,
) -> dict[str, Any]:
    """
    Fetch comprehensive aviation weather and operations data.

    Args:
        airports: List of ICAO airport codes
        modules: Data modules to fetch (metar, taf, pireps, sigmets, airmets,
                 alerts, airport_info, forecast, flights, radar)
        route_bbox: Bounding box for route (lat1, lat2, lon1, lon2)
        include_live_traffic: Include live aircraft tracking
        max_results: Max results per category

    Returns:
        Dictionary with all aviation data including risk assessment
    """
    # Validate airport codes
    validated_airports = validate_icao_codes(airports)
    if not validated_airports:
        logger.warning("No valid airport codes provided")
        validated_airports = airports  # Fall back to original input

    results: dict[str, Any] = {
        "airports": validated_airports,
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        "metars": [],
        "tafs": [],
        "pireps": [],
        "sigmets": [],
        "airmets": [],
        "alerts": [],
        "airport_info": [],
        "flights": [],
        "live_traffic": [],
        "radar": {},
        "forecasts": [],
        "risk_assessment": {},
        "sources_used": [],
    }

    async with aiohttp.ClientSession() as session:
        # Initialize clients
        avwx = AviationWeatherClient(session)
        nws = NWSClient(session)
        opensky = OpenSkyClient(session)
        radar = RadarClient(session)

        # Build task list
        tasks: list[tuple[str, Any]] = []

        # Core weather data
        if "metar" in modules or "weather" in modules:
            tasks.append(("metars", avwx.get_metar(validated_airports)))

        if "taf" in modules or "weather" in modules or "forecast" in modules:
            tasks.append(("tafs", avwx.get_taf(validated_airports)))

        if "pireps" in modules or "weather" in modules:
            tasks.append(("pireps", avwx.get_pireps(validated_airports)))

        if "sigmets" in modules or "hazards" in modules:
            tasks.append(("sigmets", avwx.get_sigmets()))

        if "airmets" in modules or "hazards" in modules:
            tasks.append(("airmets", avwx.get_airmets()))

        if "airport_info" in modules:
            tasks.append(("airport_info", avwx.get_airport_info(validated_airports)))

        if "alerts" in modules or "hazards" in modules:
            tasks.append(("alerts", nws.get_alerts_by_area()))

        # Flight tracking
        if "flights" in modules or "traffic" in modules:
            for airport in validated_airports[:MAX_AIRPORTS_FLIGHTS]:
                tasks.append((f"flights_{airport}", opensky.get_flights_by_airport(airport)))

        # Live traffic
        if include_live_traffic and route_bbox:
            tasks.append(("live_traffic", opensky.get_states(route_bbox)))

        # Radar
        if "radar" in modules:
            tasks.append(("radar", radar.get_radar_images()))

        # Execute all tasks concurrently
        if tasks:
            task_names = [t[0] for t in tasks]
            task_coros = [t[1] for t in tasks]
            responses = await asyncio.gather(*task_coros, return_exceptions=True)

            for name, response in zip(task_names, responses):
                if isinstance(response, Exception):
                    logger.error(f"Task '{name}' failed: {response}")
                    continue

                results["sources_used"].append(name)
                _store_result(results, name, response)

        # Get forecasts for airport locations
        if "forecast" in modules and results["airport_info"]:
            await _fetch_forecasts(results, nws)

        # Calculate risk assessment
        results["risk_assessment"] = calculate_risk_score(results)

    return results


def _store_result(results: dict[str, Any], name: str, response: Any) -> None:
    """Store a task result in the appropriate results field."""
    if name == "metars":
        results["metars"] = response or []
    elif name == "tafs":
        results["tafs"] = response or []
    elif name == "pireps":
        results["pireps"] = response or []
    elif name == "sigmets":
        results["sigmets"] = response or []
    elif name == "airmets":
        results["airmets"] = response or []
    elif name == "airport_info":
        results["airport_info"] = response or []
    elif name == "alerts":
        results["alerts"] = response or []
    elif name.startswith("flights_"):
        results["flights"].extend(response or [])
    elif name == "live_traffic":
        results["live_traffic"] = response or []
    elif name == "radar":
        results["radar"] = response or {}


async def _fetch_forecasts(results: dict[str, Any], nws: NWSClient) -> None:
    """Fetch NWS forecasts for airport locations."""
    for info in results["airport_info"][:MAX_AIRPORTS_FORECAST]:
        lat = info.get("latitude")
        lon = info.get("longitude")
        if lat and lon:
            try:
                forecast = await nws.get_forecast_by_point(lat, lon)
                if forecast:
                    forecast["airport"] = info.get("station_id")
                    results["forecasts"].append(forecast)
            except Exception as e:
                logger.error(f"Failed to fetch forecast for {info.get('station_id')}: {e}")
