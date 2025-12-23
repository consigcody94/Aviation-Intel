"""
Aviation Operations Intelligence API Clients

Free data sources (NO API KEY REQUIRED):
- AviationWeather.gov - METARs, TAFs, PIREPs, SIGMETs, AIRMETs
- NOAA National Weather Service - Forecasts, alerts, radar
- OpenSky Network - Live aircraft tracking
- FAA - Airport data, NOTAMs
- CheckWX - Backup METAR source
"""

import asyncio
import aiohttp
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from typing import Any
import re


class BaseClient:
    """Base API client."""

    def __init__(self, session: aiohttp.ClientSession):
        self.session = session

    async def _get(self, url: str, params: dict = None, headers: dict = None) -> dict | str:
        try:
            async with self.session.get(url, params=params, headers=headers, timeout=30) as resp:
                if resp.status == 200:
                    content_type = resp.headers.get('content-type', '')
                    if 'json' in content_type:
                        return await resp.json()
                    elif 'xml' in content_type:
                        return {"xml": await resp.text()}
                    return await resp.text()
                return {"error": f"HTTP {resp.status}"}
        except Exception as e:
            return {"error": str(e)}


class AviationWeatherClient(BaseClient):
    """
    AviationWeather.gov API - Official NOAA aviation weather data.
    Provides METARs, TAFs, PIREPs, SIGMETs, AIRMETs, and more.
    100% FREE, NO API KEY REQUIRED.
    """

    BASE_URL = "https://aviationweather.gov/api/data"

    async def get_metar(self, stations: list[str], hours: int = 2) -> list[dict]:
        """
        Get METAR observations for airports.

        Args:
            stations: List of ICAO airport codes (e.g., ['KJFK', 'KLAX'])
            hours: Hours of historical data (default 2)
        """
        params = {
            "ids": ",".join(stations),
            "format": "json",
            "hours": hours,
            "taf": "false"
        }

        result = await self._get(f"{self.BASE_URL}/metar", params=params)

        if isinstance(result, list):
            return [{
                "source": "aviationweather_metar",
                "source_name": "AviationWeather.gov METAR",
                "type": "metar",
                "station_id": m.get("icaoId", ""),
                "observation_time": m.get("obsTime", ""),
                "raw_text": m.get("rawOb", ""),
                "temp_c": m.get("temp"),
                "dewpoint_c": m.get("dewp"),
                "wind_dir": m.get("wdir"),
                "wind_speed_kt": m.get("wspd"),
                "wind_gust_kt": m.get("wgst"),
                "visibility_miles": m.get("visib"),
                "altimeter_inhg": m.get("altim"),
                "flight_category": m.get("fltcat", ""),  # VFR, MVFR, IFR, LIFR
                "clouds": m.get("clouds", []),
                "weather": m.get("wxString", ""),
                "latitude": m.get("lat"),
                "longitude": m.get("lon"),
                "elevation_m": m.get("elev"),
                "name": m.get("name", ""),
                "url": f"https://aviationweather.gov/metar/data?ids={m.get('icaoId', '')}"
            } for m in result]
        return []

    async def get_taf(self, stations: list[str]) -> list[dict]:
        """
        Get Terminal Aerodrome Forecasts (TAF) for airports.
        TAFs provide 24-30 hour forecasts for airports.
        """
        params = {
            "ids": ",".join(stations),
            "format": "json"
        }

        result = await self._get(f"{self.BASE_URL}/taf", params=params)

        if isinstance(result, list):
            return [{
                "source": "aviationweather_taf",
                "source_name": "AviationWeather.gov TAF",
                "type": "taf",
                "station_id": t.get("icaoId", ""),
                "issue_time": t.get("issueTime", ""),
                "valid_from": t.get("validTimeFrom", ""),
                "valid_to": t.get("validTimeTo", ""),
                "raw_text": t.get("rawTAF", ""),
                "forecast_periods": t.get("fcsts", []),
                "latitude": t.get("lat"),
                "longitude": t.get("lon"),
                "name": t.get("name", ""),
                "url": f"https://aviationweather.gov/taf/data?ids={t.get('icaoId', '')}"
            } for t in result]
        return []

    async def get_pireps(self, stations: list[str] = None, distance_nm: int = 200) -> list[dict]:
        """
        Get Pilot Reports (PIREPs) - real reports from pilots in flight.
        Critical for icing, turbulence, and weather conditions aloft.
        """
        params = {
            "format": "json",
            "age": 2  # Hours
        }

        if stations:
            params["ids"] = ",".join(stations)
            params["distance"] = distance_nm

        result = await self._get(f"{self.BASE_URL}/pirep", params=params)

        if isinstance(result, list):
            return [{
                "source": "aviationweather_pirep",
                "source_name": "AviationWeather.gov PIREP",
                "type": "pirep",
                "report_type": p.get("reportType", ""),  # PIREP or AIREP
                "observation_time": p.get("obsTime", ""),
                "raw_text": p.get("rawOb", ""),
                "latitude": p.get("lat"),
                "longitude": p.get("lon"),
                "altitude_ft": p.get("altFt"),
                "aircraft_type": p.get("acType", ""),
                "turbulence": p.get("tbInt", ""),  # Turbulence intensity
                "icing": p.get("icInt", ""),  # Icing intensity
                "icing_type": p.get("icType", ""),
                "sky_condition": p.get("skyCondition", ""),
                "visibility_miles": p.get("visib"),
                "weather": p.get("wxString", ""),
                "url": "https://aviationweather.gov/data/pirep/"
            } for p in result]
        return []

    async def get_sigmets(self, hazard_type: str = None) -> list[dict]:
        """
        Get SIGMETs (Significant Meteorological Information).
        Warnings for severe weather: thunderstorms, turbulence, icing, volcanic ash.
        """
        params = {"format": "json"}
        if hazard_type:
            params["hazard"] = hazard_type  # CONVECTIVE, TURB, ICE, IFR, ASH, etc.

        result = await self._get(f"{self.BASE_URL}/isigmet", params=params)

        if isinstance(result, list):
            return [{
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
                    "top": s.get("top")
                },
                "area": s.get("coords", []),
                "raw_text": s.get("rawSigmet", ""),
                "qualifier": s.get("qualifier", ""),
                "url": "https://aviationweather.gov/data/sigmet/"
            } for s in result]
        return []

    async def get_airmets(self) -> list[dict]:
        """
        Get AIRMETs (Airmen's Meteorological Information).
        Less severe than SIGMETs but still important: IFR, mountain obscuration, turbulence, icing.
        """
        params = {"format": "json"}

        result = await self._get(f"{self.BASE_URL}/gairmet", params=params)

        if isinstance(result, list):
            return [{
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
                    "top": a.get("top")
                },
                "forecast_type": a.get("forecastType", ""),
                "product": a.get("product", ""),
                "url": "https://aviationweather.gov/data/gairmet/"
            } for a in result]
        return []

    async def get_airport_info(self, stations: list[str]) -> list[dict]:
        """Get airport/station information."""
        params = {
            "ids": ",".join(stations),
            "format": "json"
        }

        result = await self._get(f"{self.BASE_URL}/stationinfo", params=params)

        if isinstance(result, list):
            return [{
                "source": "aviationweather_station",
                "source_name": "AviationWeather.gov Station",
                "type": "airport_info",
                "station_id": s.get("icaoId", ""),
                "iata_id": s.get("iataId", ""),
                "name": s.get("name", ""),
                "state": s.get("state", ""),
                "country": s.get("country", ""),
                "latitude": s.get("lat"),
                "longitude": s.get("lon"),
                "elevation_m": s.get("elev"),
                "has_metar": s.get("metar", False),
                "has_taf": s.get("taf", False),
                "url": f"https://aviationweather.gov/metar/data?ids={s.get('icaoId', '')}"
            } for s in result]
        return []


class NWSClient(BaseClient):
    """
    National Weather Service API - Detailed forecasts and alerts.
    100% FREE, NO API KEY REQUIRED.
    """

    BASE_URL = "https://api.weather.gov"

    async def get_alerts_by_area(self, state: str = None, zone: str = None) -> list[dict]:
        """Get active weather alerts for an area."""
        params = {"status": "actual", "message_type": "alert"}
        if state:
            params["area"] = state
        if zone:
            params["zone"] = zone

        headers = {"User-Agent": "AviationIntel/1.0 (contact@aviation-intel.com)"}
        result = await self._get(f"{self.BASE_URL}/alerts/active", params=params, headers=headers)

        if isinstance(result, dict) and "features" in result:
            return [{
                "source": "nws_alerts",
                "source_name": "NWS Weather Alerts",
                "type": "weather_alert",
                "alert_id": f.get("id", ""),
                "event": f.get("properties", {}).get("event", ""),
                "severity": f.get("properties", {}).get("severity", ""),
                "certainty": f.get("properties", {}).get("certainty", ""),
                "urgency": f.get("properties", {}).get("urgency", ""),
                "headline": f.get("properties", {}).get("headline", ""),
                "description": f.get("properties", {}).get("description", ""),
                "instruction": f.get("properties", {}).get("instruction", ""),
                "effective": f.get("properties", {}).get("effective", ""),
                "expires": f.get("properties", {}).get("expires", ""),
                "area_desc": f.get("properties", {}).get("areaDesc", ""),
                "sender": f.get("properties", {}).get("senderName", ""),
                "url": f.get("properties", {}).get("@id", "")
            } for f in result.get("features", [])]
        return []

    async def get_forecast_by_point(self, lat: float, lon: float) -> dict:
        """Get 7-day forecast for a specific point."""
        headers = {"User-Agent": "AviationIntel/1.0 (contact@aviation-intel.com)"}

        # First get the grid point
        point_result = await self._get(f"{self.BASE_URL}/points/{lat},{lon}", headers=headers)

        if isinstance(point_result, dict) and "properties" in point_result:
            forecast_url = point_result["properties"].get("forecast", "")
            if forecast_url:
                forecast_result = await self._get(forecast_url, headers=headers)
                if isinstance(forecast_result, dict) and "properties" in forecast_result:
                    periods = forecast_result["properties"].get("periods", [])
                    return {
                        "source": "nws_forecast",
                        "source_name": "NWS 7-Day Forecast",
                        "type": "forecast",
                        "location": f"{lat}, {lon}",
                        "generated_at": forecast_result["properties"].get("generatedAt", ""),
                        "periods": [{
                            "name": p.get("name", ""),
                            "start_time": p.get("startTime", ""),
                            "end_time": p.get("endTime", ""),
                            "temperature": p.get("temperature"),
                            "temperature_unit": p.get("temperatureUnit", ""),
                            "wind_speed": p.get("windSpeed", ""),
                            "wind_direction": p.get("windDirection", ""),
                            "short_forecast": p.get("shortForecast", ""),
                            "detailed_forecast": p.get("detailedForecast", ""),
                            "probability_of_precipitation": p.get("probabilityOfPrecipitation", {}).get("value")
                        } for p in periods[:14]],  # 7 days = 14 periods
                        "url": forecast_url
                    }
        return {}


class OpenSkyClient(BaseClient):
    """
    OpenSky Network API - Live aircraft tracking.
    FREE for non-commercial use, NO API KEY REQUIRED.
    """

    BASE_URL = "https://opensky-network.org/api"

    async def get_flights_by_airport(self, airport_icao: str, begin: int = None, end: int = None) -> list[dict]:
        """Get arrivals/departures for an airport."""
        now = int(datetime.utcnow().timestamp())
        if not begin:
            begin = now - 7200  # 2 hours ago
        if not end:
            end = now

        arrivals = await self._get_arrivals(airport_icao, begin, end)
        departures = await self._get_departures(airport_icao, begin, end)

        return arrivals + departures

    async def _get_arrivals(self, airport: str, begin: int, end: int) -> list[dict]:
        """Get arrivals at an airport."""
        params = {"airport": airport, "begin": begin, "end": end}
        result = await self._get(f"{self.BASE_URL}/flights/arrival", params=params)

        if isinstance(result, list):
            return [{
                "source": "opensky_arrivals",
                "source_name": "OpenSky Network",
                "type": "arrival",
                "icao24": f.get("icao24", ""),
                "callsign": f.get("callsign", "").strip() if f.get("callsign") else "",
                "departure_airport": f.get("estDepartureAirport", ""),
                "arrival_airport": airport,
                "first_seen": datetime.fromtimestamp(f.get("firstSeen", 0)).isoformat() if f.get("firstSeen") else "",
                "last_seen": datetime.fromtimestamp(f.get("lastSeen", 0)).isoformat() if f.get("lastSeen") else "",
                "url": f"https://opensky-network.org/aircraft-profile?icao24={f.get('icao24', '')}"
            } for f in result]
        return []

    async def _get_departures(self, airport: str, begin: int, end: int) -> list[dict]:
        """Get departures from an airport."""
        params = {"airport": airport, "begin": begin, "end": end}
        result = await self._get(f"{self.BASE_URL}/flights/departure", params=params)

        if isinstance(result, list):
            return [{
                "source": "opensky_departures",
                "source_name": "OpenSky Network",
                "type": "departure",
                "icao24": f.get("icao24", ""),
                "callsign": f.get("callsign", "").strip() if f.get("callsign") else "",
                "departure_airport": airport,
                "arrival_airport": f.get("estArrivalAirport", ""),
                "first_seen": datetime.fromtimestamp(f.get("firstSeen", 0)).isoformat() if f.get("firstSeen") else "",
                "last_seen": datetime.fromtimestamp(f.get("lastSeen", 0)).isoformat() if f.get("lastSeen") else "",
                "url": f"https://opensky-network.org/aircraft-profile?icao24={f.get('icao24', '')}"
            } for f in result]
        return []

    async def get_states(self, bbox: tuple = None) -> list[dict]:
        """
        Get current state vectors (live aircraft positions).

        Args:
            bbox: Bounding box (min_lat, max_lat, min_lon, max_lon)
        """
        params = {}
        if bbox:
            params["lamin"] = bbox[0]
            params["lamax"] = bbox[1]
            params["lomin"] = bbox[2]
            params["lomax"] = bbox[3]

        result = await self._get(f"{self.BASE_URL}/states/all", params=params)

        if isinstance(result, dict) and "states" in result:
            states = result.get("states", []) or []
            return [{
                "source": "opensky_live",
                "source_name": "OpenSky Network Live",
                "type": "aircraft_position",
                "icao24": s[0] if len(s) > 0 else "",
                "callsign": s[1].strip() if len(s) > 1 and s[1] else "",
                "origin_country": s[2] if len(s) > 2 else "",
                "longitude": s[5] if len(s) > 5 else None,
                "latitude": s[6] if len(s) > 6 else None,
                "altitude_m": s[7] if len(s) > 7 else None,
                "on_ground": s[8] if len(s) > 8 else None,
                "velocity_ms": s[9] if len(s) > 9 else None,
                "heading": s[10] if len(s) > 10 else None,
                "vertical_rate": s[11] if len(s) > 11 else None,
                "squawk": s[14] if len(s) > 14 else None,
                "url": f"https://opensky-network.org/aircraft-profile?icao24={s[0]}" if len(s) > 0 else ""
            } for s in states[:100]]  # Limit to 100 aircraft
        return []


class RadarClient(BaseClient):
    """Get radar imagery links from RainViewer."""

    RAINVIEWER_URL = "https://api.rainviewer.com/public/weather-maps.json"

    async def get_radar_images(self) -> dict:
        """Get current radar imagery URLs."""
        result = await self._get(self.RAINVIEWER_URL)

        if isinstance(result, dict):
            radar = result.get("radar", {})
            past = radar.get("past", [])
            nowcast = radar.get("nowcast", [])

            return {
                "source": "rainviewer",
                "source_name": "RainViewer Radar",
                "type": "radar_imagery",
                "host": result.get("host", ""),
                "generated": result.get("generated", ""),
                "past_images": [{
                    "time": datetime.fromtimestamp(p.get("time", 0)).isoformat(),
                    "path": p.get("path", "")
                } for p in past[-6:]],  # Last 6 frames
                "forecast_images": [{
                    "time": datetime.fromtimestamp(n.get("time", 0)).isoformat(),
                    "path": n.get("path", "")
                } for n in nowcast[:6]],  # Next 6 frames
                "url": "https://www.rainviewer.com/"
            }
        return {}


# Flight category assessment
def assess_flight_category(metar: dict) -> str:
    """
    Assess VFR/MVFR/IFR/LIFR from METAR data.

    VFR: Ceiling > 3000 AGL AND visibility > 5 SM
    MVFR: Ceiling 1000-3000 AGL OR visibility 3-5 SM
    IFR: Ceiling 500-1000 AGL OR visibility 1-3 SM
    LIFR: Ceiling < 500 AGL OR visibility < 1 SM
    """
    visibility = metar.get("visibility_miles")
    clouds = metar.get("clouds", [])

    # Find ceiling (BKN or OVC)
    ceiling = None
    for cloud in clouds:
        if isinstance(cloud, dict):
            cover = cloud.get("cover", "")
            if cover in ["BKN", "OVC", "VV"]:
                ceiling = cloud.get("base")
                break

    # Determine category
    if visibility is not None and visibility < 1:
        return "LIFR"
    if ceiling is not None and ceiling < 500:
        return "LIFR"
    if visibility is not None and visibility < 3:
        return "IFR"
    if ceiling is not None and ceiling < 1000:
        return "IFR"
    if visibility is not None and visibility < 5:
        return "MVFR"
    if ceiling is not None and ceiling < 3000:
        return "MVFR"
    return "VFR"


# Risk assessment for flights
def calculate_risk_score(data: dict) -> dict:
    """
    Calculate flight risk score based on weather data.
    Returns score 0-100 and risk factors.
    """
    score = 0
    factors = []

    metars = data.get("metars", [])
    tafs = data.get("tafs", [])
    sigmets = data.get("sigmets", [])
    airmets = data.get("airmets", [])
    pireps = data.get("pireps", [])
    alerts = data.get("alerts", [])

    # Check flight categories
    for metar in metars:
        cat = metar.get("flight_category", "VFR")
        if cat == "LIFR":
            score += 40
            factors.append(f"LIFR conditions at {metar.get('station_id')}")
        elif cat == "IFR":
            score += 25
            factors.append(f"IFR conditions at {metar.get('station_id')}")
        elif cat == "MVFR":
            score += 10
            factors.append(f"MVFR conditions at {metar.get('station_id')}")

    # Check for high winds/gusts
    for metar in metars:
        wind = metar.get("wind_speed_kt", 0) or 0
        gust = metar.get("wind_gust_kt", 0) or 0
        if gust > 30 or wind > 25:
            score += 20
            factors.append(f"Strong winds/gusts at {metar.get('station_id')}: {wind}G{gust}kt")
        elif gust > 20 or wind > 15:
            score += 10
            factors.append(f"Moderate winds at {metar.get('station_id')}: {wind}G{gust}kt")

    # Check for convective SIGMETs
    for sigmet in sigmets:
        hazard = sigmet.get("hazard", "").upper()
        if "CONVECTIVE" in hazard or "TS" in hazard:
            score += 35
            factors.append(f"Convective SIGMET active: {hazard}")
        elif "TURB" in hazard:
            score += 20
            factors.append(f"Turbulence SIGMET: {hazard}")
        elif "ICE" in hazard:
            score += 25
            factors.append(f"Icing SIGMET: {hazard}")

    # Check AIRMETs
    for airmet in airmets:
        hazard = airmet.get("hazard", "")
        if hazard:
            score += 10
            factors.append(f"AIRMET for {hazard}")

    # Check PIREPs for turbulence/icing
    for pirep in pireps:
        turb = pirep.get("turbulence", "")
        ice = pirep.get("icing", "")
        if "SEV" in str(turb).upper() or "SEV" in str(ice).upper():
            score += 25
            factors.append(f"Severe turbulence/icing reported: {turb} {ice}")
        elif "MOD" in str(turb).upper() or "MOD" in str(ice).upper():
            score += 15
            factors.append(f"Moderate turbulence/icing reported")

    # Check NWS alerts
    for alert in alerts:
        severity = alert.get("severity", "").lower()
        event = alert.get("event", "")
        if severity == "extreme":
            score += 40
            factors.append(f"Extreme weather alert: {event}")
        elif severity == "severe":
            score += 30
            factors.append(f"Severe weather alert: {event}")
        elif severity == "moderate":
            score += 15
            factors.append(f"Weather alert: {event}")

    # Cap at 100
    score = min(score, 100)

    # Determine risk level
    if score >= 70:
        level = "HIGH"
        recommendation = "Flight not recommended. Significant hazards present."
    elif score >= 40:
        level = "MODERATE"
        recommendation = "Exercise caution. Review all weather products carefully."
    elif score >= 20:
        level = "LOW"
        recommendation = "Generally favorable. Monitor conditions."
    else:
        level = "MINIMAL"
        recommendation = "Good flying conditions expected."

    return {
        "score": score,
        "level": level,
        "recommendation": recommendation,
        "factors": factors[:10]  # Top 10 factors
    }


async def fetch_aviation_data(
    airports: list[str],
    modules: list[str],
    route_bbox: tuple = None,
    include_live_traffic: bool = False,
    max_results: int = 50
) -> dict:
    """
    Fetch comprehensive aviation weather and operations data.

    Args:
        airports: List of ICAO airport codes
        modules: Data modules to fetch
        route_bbox: Bounding box for route (lat1, lat2, lon1, lon2)
        include_live_traffic: Include live aircraft tracking
        max_results: Max results per category

    Returns:
        Dictionary with all aviation data
    """
    results = {
        "airports": airports,
        "timestamp": datetime.utcnow().isoformat() + "Z",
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
        "sources_used": []
    }

    async with aiohttp.ClientSession() as session:
        tasks = []
        task_names = []

        avwx = AviationWeatherClient(session)
        nws = NWSClient(session)
        opensky = OpenSkyClient(session)
        radar = RadarClient(session)

        # METARs (always fetch for airports)
        if "metar" in modules or "weather" in modules:
            tasks.append(avwx.get_metar(airports))
            task_names.append("metars")

        # TAFs
        if "taf" in modules or "weather" in modules or "forecast" in modules:
            tasks.append(avwx.get_taf(airports))
            task_names.append("tafs")

        # PIREPs
        if "pireps" in modules or "weather" in modules:
            tasks.append(avwx.get_pireps(airports))
            task_names.append("pireps")

        # SIGMETs
        if "sigmets" in modules or "hazards" in modules:
            tasks.append(avwx.get_sigmets())
            task_names.append("sigmets")

        # AIRMETs
        if "airmets" in modules or "hazards" in modules:
            tasks.append(avwx.get_airmets())
            task_names.append("airmets")

        # Airport info
        if "airport_info" in modules:
            tasks.append(avwx.get_airport_info(airports))
            task_names.append("airport_info")

        # NWS Alerts (for US airports)
        if "alerts" in modules or "hazards" in modules:
            tasks.append(nws.get_alerts_by_area())
            task_names.append("alerts")

        # Flight tracking
        if "flights" in modules or "traffic" in modules:
            for airport in airports[:3]:  # Limit to 3 airports
                tasks.append(opensky.get_flights_by_airport(airport))
                task_names.append(f"flights_{airport}")

        # Live traffic
        if include_live_traffic and route_bbox:
            tasks.append(opensky.get_states(route_bbox))
            task_names.append("live_traffic")

        # Radar
        if "radar" in modules:
            tasks.append(radar.get_radar_images())
            task_names.append("radar")

        # Execute all tasks
        if tasks:
            responses = await asyncio.gather(*tasks, return_exceptions=True)

            for name, response in zip(task_names, responses):
                if isinstance(response, Exception):
                    continue

                results["sources_used"].append(name)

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

        # Get forecasts for airport locations
        if "forecast" in modules and results["airport_info"]:
            for info in results["airport_info"][:2]:  # Limit forecast fetches
                lat = info.get("latitude")
                lon = info.get("longitude")
                if lat and lon:
                    forecast = await nws.get_forecast_by_point(lat, lon)
                    if forecast:
                        forecast["airport"] = info.get("station_id")
                        results["forecasts"].append(forecast)

        # Calculate risk assessment
        results["risk_assessment"] = calculate_risk_score(results)

    return results
