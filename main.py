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

import asyncio
import os
from datetime import datetime
from apify import Actor

from .api_clients import fetch_aviation_data, calculate_risk_score


# METAR decoder for plain English
def decode_metar(metar: dict) -> str:
    """Decode METAR to plain English summary."""
    parts = []

    station = metar.get("station_id", "Unknown")
    name = metar.get("name", "")
    parts.append(f"**{station}** ({name})" if name else f"**{station}**")

    # Flight category
    cat = metar.get("flight_category", "")
    cat_desc = {
        "VFR": "VFR (Visual Flight Rules) - Good visibility",
        "MVFR": "MVFR (Marginal VFR) - Reduced visibility/ceiling",
        "IFR": "IFR (Instrument Flight Rules) - Low visibility/ceiling",
        "LIFR": "LIFR (Low IFR) - Very low visibility/ceiling"
    }
    parts.append(f"Conditions: {cat_desc.get(cat, cat)}")

    # Temperature
    temp = metar.get("temp_c")
    dewpoint = metar.get("dewpoint_c")
    if temp is not None:
        temp_f = round(temp * 9/5 + 32)
        parts.append(f"Temperature: {temp}°C ({temp_f}°F)")
        if dewpoint is not None:
            spread = temp - dewpoint
            if spread <= 3:
                parts.append(f"  ⚠️ Temp/dewpoint spread only {spread}°C - fog/mist possible")

    # Wind
    wind_dir = metar.get("wind_dir")
    wind_spd = metar.get("wind_speed_kt", 0)
    wind_gust = metar.get("wind_gust_kt")
    if wind_spd:
        wind_str = f"Wind: {wind_dir}° at {wind_spd} knots"
        if wind_gust:
            wind_str += f", gusting {wind_gust} knots"
            try:
                if float(wind_gust) >= 25:
                    wind_str += " ⚠️ Strong gusts"
            except (ValueError, TypeError):
                pass
        parts.append(wind_str)

    # Visibility
    vis = metar.get("visibility_miles")
    if vis is not None:
        try:
            vis_num = float(vis)
        except (ValueError, TypeError):
            vis_num = 0
        if vis_num >= 10:
            parts.append(f"Visibility: {vis}+ statute miles (excellent)")
        elif vis_num >= 5:
            parts.append(f"Visibility: {vis} statute miles (good)")
        elif vis_num >= 3:
            parts.append(f"Visibility: {vis} statute miles (marginal) ⚠️")
        else:
            parts.append(f"Visibility: {vis} statute miles (poor) ⚠️")

    # Clouds
    clouds = metar.get("clouds", [])
    if clouds:
        cloud_strs = []
        for c in clouds:
            if isinstance(c, dict):
                cover = c.get("cover", "")
                base = c.get("base", "")
                cover_desc = {
                    "FEW": "Few",
                    "SCT": "Scattered",
                    "BKN": "Broken",
                    "OVC": "Overcast",
                    "VV": "Vertical Visibility"
                }
                cloud_strs.append(f"{cover_desc.get(cover, cover)} at {base} ft")
        if cloud_strs:
            parts.append(f"Clouds: {', '.join(cloud_strs)}")

    # Weather phenomena
    wx = metar.get("weather", "")
    if wx:
        parts.append(f"Weather: {wx}")

    # Altimeter
    alt = metar.get("altimeter_inhg")
    if alt:
        parts.append(f"Altimeter: {alt} inHg")

    return "\n".join(parts)


def decode_taf(taf: dict) -> str:
    """Decode TAF to plain English summary."""
    parts = []

    station = taf.get("station_id", "")
    valid_from = taf.get("valid_from", "")
    valid_to = taf.get("valid_to", "")

    parts.append(f"**{station} Terminal Aerodrome Forecast**")
    parts.append(f"Valid: {valid_from} to {valid_to}")

    periods = taf.get("forecast_periods", [])
    for i, period in enumerate(periods[:8]):  # Limit to 8 periods
        if isinstance(period, dict):
            time_from = period.get("timeFrom", "")
            time_to = period.get("timeTo", "")
            change = period.get("change", "FM")  # FM, TEMPO, BECMG, PROB

            period_str = f"\n{change} {time_from}-{time_to}:"

            wind = period.get("wspd")
            wind_dir = period.get("wdir")
            if wind:
                period_str += f" Wind {wind_dir}@{wind}kt"

            vis = period.get("visib")
            if vis:
                period_str += f", Vis {vis}sm"

            clouds = period.get("clouds", [])
            if clouds:
                cloud_info = ", ".join([f"{c.get('cover')}{c.get('base')}" for c in clouds if isinstance(c, dict)])
                if cloud_info:
                    period_str += f", {cloud_info}"

            parts.append(period_str)

    return "\n".join(parts)


def generate_briefing(data: dict) -> str:
    """Generate a comprehensive flight briefing from collected data."""
    briefing_parts = []

    # Header
    airports = ", ".join(data.get("airports", []))
    timestamp = data.get("timestamp", "")
    briefing_parts.append(f"# AVIATION WEATHER BRIEFING")
    briefing_parts.append(f"Airports: {airports}")
    briefing_parts.append(f"Generated: {timestamp}")
    briefing_parts.append("")

    # Risk Assessment
    risk = data.get("risk_assessment", {})
    score = risk.get("score", 0)
    level = risk.get("level", "UNKNOWN")
    recommendation = risk.get("recommendation", "")

    risk_emoji = {"HIGH": "🔴", "MODERATE": "🟡", "LOW": "🟢", "MINIMAL": "✅"}.get(level, "⚪")

    briefing_parts.append(f"## FLIGHT RISK ASSESSMENT")
    briefing_parts.append(f"{risk_emoji} **{level}** (Score: {score}/100)")
    briefing_parts.append(f"{recommendation}")

    factors = risk.get("factors", [])
    if factors:
        briefing_parts.append("\nRisk Factors:")
        for factor in factors:
            briefing_parts.append(f"  - {factor}")
    briefing_parts.append("")

    # Current Conditions (METARs)
    metars = data.get("metars", [])
    if metars:
        briefing_parts.append("## CURRENT CONDITIONS (METAR)")
        for metar in metars:
            briefing_parts.append(decode_metar(metar))
            briefing_parts.append(f"Raw: `{metar.get('raw_text', '')}`")
            briefing_parts.append("")

    # Forecasts (TAFs)
    tafs = data.get("tafs", [])
    if tafs:
        briefing_parts.append("## TERMINAL FORECASTS (TAF)")
        for taf in tafs:
            briefing_parts.append(decode_taf(taf))
            briefing_parts.append(f"Raw: `{taf.get('raw_text', '')}`")
            briefing_parts.append("")

    # Hazards
    sigmets = data.get("sigmets", [])
    airmets = data.get("airmets", [])
    if sigmets or airmets:
        briefing_parts.append("## HAZARDOUS WEATHER")

        if sigmets:
            briefing_parts.append("\n### SIGMETs (Significant Weather)")
            for sig in sigmets:
                briefing_parts.append(f"⚠️ **{sig.get('hazard', 'Unknown')}**")
                briefing_parts.append(f"   Valid: {sig.get('valid_from', '')} to {sig.get('valid_to', '')}")
                fl = sig.get('flight_levels', {})
                if fl.get('base') or fl.get('top'):
                    briefing_parts.append(f"   Altitudes: FL{fl.get('base', '???')} to FL{fl.get('top', '???')}")
                if sig.get('raw_text'):
                    briefing_parts.append(f"   Raw: `{sig.get('raw_text', '')[:200]}`")
                briefing_parts.append("")

        if airmets:
            briefing_parts.append("\n### AIRMETs")
            for air in airmets:
                briefing_parts.append(f"⚡ {air.get('hazard', 'Unknown')} - {air.get('severity', '')}")
    briefing_parts.append("")

    # PIREPs
    pireps = data.get("pireps", [])
    if pireps:
        briefing_parts.append("## PILOT REPORTS (PIREPs)")
        for pirep in pireps[:10]:
            alt = pirep.get("altitude_ft", "???")
            turb = pirep.get("turbulence", "")
            ice = pirep.get("icing", "")
            briefing_parts.append(f"• FL{alt}: {pirep.get('aircraft_type', 'Unknown aircraft')}")
            if turb:
                briefing_parts.append(f"  Turbulence: {turb}")
            if ice:
                briefing_parts.append(f"  Icing: {ice} ({pirep.get('icing_type', '')})")
            briefing_parts.append(f"  Time: {pirep.get('observation_time', '')}")
        briefing_parts.append("")

    # NWS Alerts
    alerts = data.get("alerts", [])
    if alerts:
        briefing_parts.append("## WEATHER ALERTS")
        for alert in alerts[:5]:
            severity = alert.get("severity", "").upper()
            sev_emoji = {"EXTREME": "🚨", "SEVERE": "⚠️", "MODERATE": "⚡"}.get(severity, "ℹ️")
            briefing_parts.append(f"{sev_emoji} **{alert.get('event', '')}**")
            briefing_parts.append(f"   {alert.get('headline', '')}")
            briefing_parts.append(f"   Expires: {alert.get('expires', '')}")
        briefing_parts.append("")

    # Extended Forecast
    forecasts = data.get("forecasts", [])
    if forecasts:
        briefing_parts.append("## EXTENDED FORECAST")
        for fc in forecasts:
            briefing_parts.append(f"\n### {fc.get('airport', 'Area')} 7-Day Outlook")
            periods = fc.get("periods", [])
            for period in periods[:6]:
                briefing_parts.append(f"**{period.get('name', '')}**: {period.get('short_forecast', '')}")
                briefing_parts.append(f"   Temp: {period.get('temperature', '')}°{period.get('temperature_unit', 'F')}, Wind: {period.get('wind_speed', '')} {period.get('wind_direction', '')}")
        briefing_parts.append("")

    # Traffic Summary
    flights = data.get("flights", [])
    if flights:
        arrivals = [f for f in flights if f.get("type") == "arrival"]
        departures = [f for f in flights if f.get("type") == "departure"]
        briefing_parts.append("## RECENT TRAFFIC")
        briefing_parts.append(f"Arrivals: {len(arrivals)} | Departures: {len(departures)}")
        briefing_parts.append("")

    # Data Sources
    sources = data.get("sources_used", [])
    if sources:
        briefing_parts.append("---")
        briefing_parts.append(f"*Data sources: {', '.join(set(sources))}*")

    return "\n".join(briefing_parts)


async def analyze_with_ai(data: dict, query: str, model_name: str) -> dict:
    """Use CrewAI to analyze aviation data."""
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
            verbose=False
        )

        # Prepare data summary
        metars_summary = "\n".join([
            f"{m.get('station_id')}: {m.get('flight_category')} - {m.get('raw_text', '')}"
            for m in data.get("metars", [])
        ])

        tafs_summary = "\n".join([
            f"{t.get('station_id')}: {t.get('raw_text', '')}"
            for t in data.get("tafs", [])
        ])

        sigmets_summary = "\n".join([
            f"{s.get('hazard')}: {s.get('raw_text', '')[:150]}"
            for s in data.get("sigmets", [])
        ]) or "No active SIGMETs"

        pireps_summary = "\n".join([
            f"FL{p.get('altitude_ft', '???')}: Turb={p.get('turbulence', 'None')}, Ice={p.get('icing', 'None')}"
            for p in data.get("pireps", [])[:10]
        ]) or "No recent PIREPs"

        risk = data.get("risk_assessment", {})

        analysis_task = Task(
            description=f"""Analyze this aviation weather data and provide a comprehensive flight briefing.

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
6. Critical watch items during flight""",
            expected_output="Comprehensive aviation weather briefing with actionable recommendations",
            agent=analyst
        )

        crew = Crew(
            agents=[analyst],
            tasks=[analysis_task],
            verbose=False
        )

        result = crew.kickoff()
        return {
            "ai_analysis": str(result),
            "analyst": "Aviation Weather Analyst",
            "model": model_name
        }

    except Exception as e:
        return {"error": str(e)}


async def main():
    """Main entry point for Aviation Operations Intelligence Agent."""
    async with Actor:
        # Get input
        actor_input = await Actor.get_input() or {}

        # Input parameters
        airports = actor_input.get("airports", ["KJFK"])
        if isinstance(airports, str):
            airports = [a.strip().upper() for a in airports.split(",")]
        else:
            airports = [a.strip().upper() for a in airports]

        modules = actor_input.get("modules", [
            "metar", "taf", "pireps", "sigmets", "airmets",
            "alerts", "airport_info", "forecast"
        ])

        include_traffic = actor_input.get("include_traffic", False)
        include_ai_analysis = actor_input.get("include_ai_analysis", True)
        model_name = actor_input.get("model_name", "gemini/gemini-2.0-flash")
        api_key = actor_input.get("api_key", "")

        # Route bounding box (optional)
        route_bbox = actor_input.get("route_bbox")  # [min_lat, max_lat, min_lon, max_lon]

        Actor.log.info(f"Fetching aviation data for: {airports}")
        Actor.log.info(f"Modules: {modules}")

        # Set API key based on model selection
        if api_key:
            if "gemini" in model_name.lower():
                os.environ["GEMINI_API_KEY"] = api_key
            elif "gpt" in model_name.lower():
                os.environ["OPENAI_API_KEY"] = api_key
            elif "claude" in model_name.lower():
                os.environ["ANTHROPIC_API_KEY"] = api_key

        # Check for API keys
        has_api_key = any([
            os.environ.get("OPENAI_API_KEY"),
            os.environ.get("GEMINI_API_KEY"),
            os.environ.get("ANTHROPIC_API_KEY")
        ])

        # Fetch all aviation data
        data = await fetch_aviation_data(
            airports=airports,
            modules=modules,
            route_bbox=tuple(route_bbox) if route_bbox else None,
            include_live_traffic=include_traffic,
            max_results=50
        )

        Actor.log.info(f"Data collected from {len(data.get('sources_used', []))} sources")
        Actor.log.info(f"METARs: {len(data.get('metars', []))}, TAFs: {len(data.get('tafs', []))}")
        Actor.log.info(f"Risk Score: {data.get('risk_assessment', {}).get('score', 0)}/100")

        # Generate text briefing
        briefing = generate_briefing(data)

        # AI Analysis
        ai_analysis = {}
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
        output = {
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
            "ai_enabled": bool(ai_analysis and "ai_analysis" in ai_analysis)
        }

        # Push to dataset
        await Actor.push_data(output)

        # Charge for usage (pay-per-event)
        try:
            await Actor.charge(
                event_name='aviation-briefing',
                count=len(airports)
            )
        except Exception:
            pass

        Actor.log.info(f"Aviation briefing complete for {len(airports)} airports")
        Actor.log.info(f"Risk Level: {data.get('risk_assessment', {}).get('level', 'Unknown')}")


if __name__ == "__main__":
    asyncio.run(main())
