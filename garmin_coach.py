import os
import json
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import requests
from dotenv import load_dotenv
from garminconnect import Garmin
from google import genai
from google.genai import types

load_dotenv()

GARMIN_EMAIL = os.getenv("GARMIN_EMAIL")
GARMIN_PASSWORD = os.getenv("GARMIN_PASSWORD")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

LOCAL_TZ = ZoneInfo("Europe/Stockholm")
STATE_FILE = "state.json"
PUBMED_CACHE_FILE = "pubmed_cache.json"
DASHBOARD_FILE = "dashboard_data.json"
TOKEN_DIR = ".garmin_tokens"
MODEL_NAME = "models/gemini-3.5-flash-lite"

TELEGRAM_API_BASE = "https://api.telegram.org"
PUBMED_EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
PUBMED_ARTICLE_BASE = "https://pubmed.ncbi.nlm.nih.gov"

DAYS_SV = ["Måndag", "Tisdag", "Onsdag", "Torsdag", "Fredag", "Lördag", "Söndag"]


def now_local():
    return datetime.now(LOCAL_TZ)


def sanitize_no_placeholders(text):
    """Stoppar platshållare (t.ex. 'X veckor', '[TBD]', 'TODO') innan visning."""
    if not text:
        return ""
    cleaned = str(text)
    cleaned = re.sub(r"\bX\s+veckor\b", "kommande veckor", cleaned)
    cleaned = re.sub(r"\[(TBD|TODO|X|FYLL I)\]", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def format_pace(sec_per_km):
    """Formaterar sekunder per km till M:SS min/km."""
    if not sec_per_km or sec_per_km <= 0:
        return None
    mins = int(round(sec_per_km) // 60)
    secs = int(round(sec_per_km) % 60)
    return f"{mins}:{secs:02d} min/km"


def parse_pace_to_sec(pace_str):
    """Omvandlar '4:36 min/km' eller '4:36' till sekunder per km."""
    if not pace_str:
        return None
    match = re.search(r"(\d+):(\d{2})", str(pace_str))
    if not match:
        return None
    return int(match.group(1)) * 60 + int(match.group(2))


def calculate_zone_tables(profile):
    """
    REGELMOTOR (Uppgift 1):
    Räknar ut exakta cykel- och löpzoner i kod utifrån FTP, tröskelfart och LTHR.
    """
    ftp = profile.get("ftp_watt") or 225
    lt_pace_str = profile.get("lt_pace") or "4:36 min/km"
    lt_sec = parse_pace_to_sec(lt_pace_str) or 276
    lthr = profile.get("lt_hr") or 172

    cycling_zones = {
        "Z1": {
            "namn": "Återhämtning",
            "pct": "<=55%",
            "min_w": 0,
            "max_w": round(ftp * 0.55),
            "label": f"<{round(ftp * 0.55) + 1} W",
        },
        "Z2": {
            "namn": "Uthållighet",
            "pct": "56-75%",
            "min_w": round(ftp * 0.56),
            "max_w": round(ftp * 0.75),
            "label": f"{round(ftp * 0.56)}-{round(ftp * 0.75)} W",
        },
        "Z3": {
            "namn": "Tempo",
            "pct": "76-90%",
            "min_w": round(ftp * 0.76),
            "max_w": round(ftp * 0.90),
            "label": f"{round(ftp * 0.76)}-{round(ftp * 0.90)} W",
        },
        "Z4": {
            "namn": "Tröskel",
            "pct": "91-105%",
            "min_w": round(ftp * 0.91),
            "max_w": round(ftp * 1.05),
            "label": f"{round(ftp * 0.91)}-{round(ftp * 1.05)} W",
        },
        "Z5": {
            "namn": "VO2max",
            "pct": "106-120%",
            "min_w": round(ftp * 1.06),
            "max_w": round(ftp * 1.20),
            "label": f"{round(ftp * 1.06)}-{round(ftp * 1.20)} W",
        },
    }

    lt_speed = 1000.0 / lt_sec

    def pace_range(pct_low, pct_high):
        slow_sec = 1000.0 / (lt_speed * pct_low)
        fast_sec = 1000.0 / (lt_speed * pct_high)
        return f"{format_pace(fast_sec).replace(' min/km', '')}-{format_pace(slow_sec)}"

    running_zones = {
        "Z1": {
            "namn": "Återhämtning",
            "pace_label": f">{format_pace(1000.0 / (lt_speed * 0.78))}",
            "hr_label": f"<{round(lthr * 0.81)} bpm",
            "max_hr": round(lthr * 0.81),
        },
        "Z2": {
            "namn": "Uthållighet",
            "pace_label": pace_range(0.78, 0.88),
            "hr_label": f"{round(lthr * 0.81)}-{round(lthr * 0.89)} bpm",
            "max_hr": round(lthr * 0.89),
        },
        "Z3": {
            "namn": "Tempo / Maraton",
            "pace_label": pace_range(0.89, 0.95),
            "hr_label": f"{round(lthr * 0.90)}-{round(lthr * 0.94)} bpm",
            "max_hr": round(lthr * 0.94),
        },
        "Z4": {
            "namn": "Tröskel",
            "pace_label": pace_range(0.96, 1.02),
            "hr_label": f"{round(lthr * 0.95)}-{round(lthr * 1.01)} bpm",
            "max_hr": round(lthr * 1.01),
        },
        "Z5": {
            "namn": "VO2max",
            "pace_label": pace_range(1.03, 1.12),
            "hr_label": f">{round(lthr * 1.01)} bpm",
            "max_hr": round(lthr * 1.08),
        },
    }

    return {
        "baserad_pa_ftp_watt": ftp,
        "ftp_datum": profile.get("ftp_updated_at") or now_local().date().isoformat(),
        "baserad_pa_troskelfart": format_pace(lt_sec),
        "troskelfart_datum": profile.get("lt_updated_at") or now_local().date().isoformat(),
        "baserad_pa_lthr": lthr,
        "cykel": cycling_zones,
        "lopning": running_zones,
    }


def build_phase_roadmap(profile, zones):
    """
    UPPGIFT 0 & 5: FASPLAN BAKLÄNGES FRÅN LOPPDATUM + LOPPFART & 6-VECKORS DELMÅL.
    Räknar fram Bas, Bygg, Topp, Nedtrappning, avstämning mot 6-veckors delmål
    samt tävlingsfart och kolhydratintag per timme utifrån valt huvudmål.
    """
    race_str = profile.get("race_date") or "2027-08-15"
    goal_time = profile.get("goal_time") or "12:00:00"
    try:
        y, m, d = map(int, race_str.split("-"))
        race_date = datetime(y, m, d, tzinfo=LOCAL_TZ)
    except Exception:
        race_date = datetime(2027, 8, 15, tzinfo=LOCAL_TZ)

    today = now_local()
    weeks_left = max(0, (race_date - today).days // 7)
    ftp = float(zones.get("baserad_pa_ftp_watt") or 225)
    lt_sec = parse_pace_to_sec(zones.get("baserad_pa_troskelfart") or "4:36") or 276

    taper_start = (race_date - timedelta(weeks=3)).date().isoformat()
    peak_start = (race_date - timedelta(weeks=11)).date().isoformat()
    build_start = (race_date - timedelta(weeks=23)).date().isoformat()

    if weeks_left <= 3:
        current_phase = "Nedtrappning (Taper)"
    elif weeks_left <= 11:
        current_phase = "Toppning (Peak)"
    elif weeks_left <= 23:
        current_phase = "Uppbyggnad (Build)"
    else:
        current_phase = "Grundträning (Base)"

    weeks_into_block = (52 - (weeks_left % 52)) % 6
    weeks_to_checkpoint = 6 - weeks_into_block if weeks_into_block > 0 else 6
    next_checkpoint_date = (today + timedelta(weeks=weeks_to_checkpoint)).date().isoformat()

    # Delmål var 6:e vecka (hämtas från profil om satt, annars +8 W och -4 sek/km)
    target_ftp_6w = int(profile.get("goal_ftp_6w") or round(ftp + 8))
    target_lt_6w_str = profile.get("goal_lt_pace_6w") or format_pace(max(200, lt_sec - 4)).replace(" min/km", "")
    target_lt_6w_sec = parse_pace_to_sec(target_lt_6w_str) or max(200, lt_sec - 4)
    target_swim_6w = int(profile.get("goal_swim_m_6w") or 3000)

    # Avstämning mot delmål (Före / I fas / Efter)
    ftp_diff = round(ftp - target_ftp_6w)
    if ftp_diff >= 0:
        ftp_status = f"Före/I fas ({round(ftp)} W mot mål {target_ftp_6w} W)"
    elif ftp_diff >= -6:
        ftp_status = f"I fas ({round(ftp)} W, {abs(ftp_diff)} W kvar till {target_ftp_6w} W)"
    else:
        ftp_status = f"Efter ({round(ftp)} W mot mål {target_ftp_6w} W)"

    pace_diff = round(lt_sec - target_lt_6w_sec)  # positivt = nuvarande är långsammare än mål
    if pace_diff <= 0:
        pace_status = f"Före/I fas ({format_pace(lt_sec)} mot mål {target_lt_6w_str}/km)"
    elif pace_diff <= 5:
        pace_status = f"I fas ({format_pace(lt_sec)}, {pace_diff} sek/km kvar till {target_lt_6w_str}/km)"
    else:
        pace_status = f"Efter ({format_pace(lt_sec)} mot mål {target_lt_6w_str}/km)"

    # Anpassa tävlingsfart efter måltid (t.ex. 11:00 vs 12:00)
    goal_parts = str(goal_time).split(":")
    goal_hours = (int(goal_parts[0]) if len(goal_parts) > 0 and goal_parts[0].isdigit() else 12) + (
        int(goal_parts[1]) / 60.0 if len(goal_parts) > 1 and goal_parts[1].isdigit() else 0.0
    )
    if goal_hours <= 11.25:
        bike_if_low, bike_if_high = 0.70, 0.75
        run_factor = 1.21
    elif goal_hours <= 11.75:
        bike_if_low, bike_if_high = 0.68, 0.72
        run_factor = 1.25
    else:
        bike_if_low, bike_if_high = 0.65, 0.70
        run_factor = 1.28

    race_bike_low = round(ftp * bike_if_low)
    race_bike_high = round(ftp * bike_if_high)
    race_run_sec = round(lt_sec * run_factor)

    return {
        "race_date": race_str,
        "goal_time": goal_time,
        "weeks_left": weeks_left,
        "current_phase": current_phase,
        "faser_baklanges": [
            {"namn": "1. Grundträning (Bas)", "period": f"Nu → {build_start}", "fokus": "Jämn aerob bas (11–13,5 h/v, ~80% Z1–Z2), styrka & simteknik"},
            {"namn": "2. Uppbyggnad (Bygg)", "period": f"{build_start} → {peak_start}", "fokus": "Tröskelkapacitet & längre distanspass"},
            {"namn": "3. Tävlingsförberedande (Topp)", "period": f"{peak_start} → {taper_start}", "fokus": "Tävlingsfart, brick-pass & magträning (g/h)"},
            {"namn": "4. Nedtrappning (Taper)", "period": f"{taper_start} → {race_str}", "fokus": "Sänkt volym (-40–50%), bibehållen spets & full återhämtning"},
        ],
        "delmal_6v": {
            "nasta_testdatum": next_checkpoint_date,
            "veckor_till_test": weeks_to_checkpoint,
            "mal_ftp": f"{target_ftp_6w} W",
            "status_ftp": ftp_status,
            "mal_troskelfart": f"{target_lt_6w_str}/km",
            "status_troskelfart": pace_status,
            "mal_sim": f"{target_swim_6w} m sammanhängande frisim i jämn aerob fart",
        },
        "loppfart_och_nutrition": {
            "mal_tid": f"Sub {goal_time}",
            "cykel_watt": f"{race_bike_low}–{race_bike_high} W ({round(bike_if_low*100)}–{round(bike_if_high*100)}% av FTP)",
            "cykel_kolhydrater": "75–90 g kolhydrater/timme + 600–800 mg natrium/timme",
            "lopning_tempo": f"{format_pace(race_run_sec)} – {format_pace(race_run_sec + 12)}",
            "lopning_kolhydrater": "60–75 g kolhydrater/timme (gel + sportdryck)",
        },
    }


def build_garmin_structured_workout(day_obj, zones):
    """UPPGIFT 5: STRUKTURERAT PASS REDO FÖR GARMIN-KLOCKAN."""
    gren = day_obj.get("gren")
    zon = day_obj.get("zon", "Z2")
    minuter = int(day_obj.get("minuter") or 0)
    if gren == "vila" or minuter <= 0:
        return None

    warm_min = min(15, max(8, round(minuter * 0.2)))
    cool_min = min(10, max(5, round(minuter * 0.15)))
    main_min = max(10, minuter - warm_min - cool_min)

    if gren == "cykel":
        z_main = zones["cykel"][zon]
        z_easy = zones["cykel"]["Z1"]
        return {
            "sport": "CYCLING",
            "workoutName": f"IM-Coach: {day_obj['titel']}",
            "steps": [
                {"step": "Uppvärmning", "duration_min": warm_min, "target": f"Z1 ({z_easy['label']})"},
                {"step": f"Huvudblock ({zon})", "duration_min": main_min, "target": f"{z_main['label']} ({z_main['pct']} FTP)"},
                {"step": "Nedvarvning", "duration_min": cool_min, "target": f"Z1 ({z_easy['label']})"},
            ],
        }
    if gren == "lopning":
        z_main = zones["lopning"][zon]
        z_easy = zones["lopning"]["Z1"]
        return {
            "sport": "RUNNING",
            "workoutName": f"IM-Coach: {day_obj['titel']}",
            "steps": [
                {"step": "Uppvärmning", "duration_min": warm_min, "target": f"Z1 ({z_easy['pace_label']})"},
                {"step": f"Huvudblock ({zon})", "duration_min": main_min, "target": f"{z_main['pace_label']} ({z_main['hr_label']})"},
                {"step": "Nedvarvning", "duration_min": cool_min, "target": f"Z1 ({z_easy['pace_label']})"},
            ],
        }
    return {
        "sport": gren.upper(),
        "workoutName": f"IM-Coach: {day_obj['titel']}",
        "steps": [
            {"step": "Huvudpass", "duration_min": minuter, "target": day_obj.get("target_label", "")},
        ],
    }


def calculate_pmc_metrics(activities, workout_logs=None):
    """UPPGIFT 4: BELASTNINGSKURVA (Fitness CTL, Trötthet ATL & Form TSB)."""
    today = now_local().date()
    start_day = today - timedelta(days=83)
    daily_load = {(start_day + timedelta(days=i)).isoformat(): 0.0 for i in range(84)}

    rpe_map = {}
    for w in (workout_logs or []):
        if w.get("activity_id") and w.get("srpe_load"):
            rpe_map[str(w["activity_id"])] = float(w["srpe_load"])

    for act in (activities or []):
        start_str = act.get("startTimeLocal")
        if not start_str:
            continue
        day_key = start_str[:10]
        if day_key not in daily_load:
            continue

        act_id = str(act.get("activityId"))
        garmin_load = float(act.get("activityTrainingLoad") or 0)
        if garmin_load > 0:
            load_val = garmin_load
        elif act_id in rpe_map:
            load_val = rpe_map[act_id] / 8.0
        else:
            dur_min = (act.get("duration") or 0) / 60.0
            load_val = dur_min * 0.75

        daily_load[day_key] += load_val

    ctl = 0.0
    atl = 0.0
    series = []

    for i in range(84):
        d_str = (start_day + timedelta(days=i)).isoformat()
        tss = daily_load[d_str]
        ctl = ctl + (tss - ctl) / 42.0
        atl = atl + (tss - atl) / 7.0
        tsb = ctl - atl
        series.append({
            "date": d_str,
            "load": round(tss, 1),
            "ctl": round(ctl, 1),
            "atl": round(atl, 1),
            "tsb": round(tsb, 1),
        })

    latest = series[-1] if series else {"ctl": 0.0, "atl": 0.0, "tsb": 0.0}
    return {
        "current": latest,
        "series_42d": series[-42:],
    }


def match_planned_vs_actual(detailed_act, state):
    """UPPGIFT 4: PASSANALYS PLAN MOT UTFALL."""
    plan = state.get("structured_weekly_plan") or {}
    dagar = plan.get("dagar") or []
    start_str = detailed_act.get("starttid") or ""

    try:
        act_dt = datetime.strptime(start_str[:19], "%Y-%m-%d %H:%M:%S")
        day_name = DAYS_SV[act_dt.weekday()]
    except Exception:
        day_name = DAYS_SV[now_local().weekday()]

    act_type = (detailed_act.get("typ") or "").lower()
    if "cycl" in act_type or "bik" in act_type:
        act_sport = "cykel"
    elif "run" in act_type:
        act_sport = "lopning"
    elif "swim" in act_type:
        act_sport = "sim"
    else:
        act_sport = "styrka"

    planned_day = next((d for d in dagar if d["dag"] == day_name and d["gren"] == act_sport), None)
    if not planned_day:
        planned_day = next((d for d in dagar if d["gren"] == act_sport), None)

    dur_min = detailed_act.get("duration_min") or 0
    dist_km = detailed_act.get("distans_km") or 0
    avg_hr = (detailed_act.get("puls_och_drift") or {}).get("snitt")
    cyc_info = detailed_act.get("cykel_och_simning") or {}
    avg_w = cyc_info.get("snitteffekt_watt")
    np_w = cyc_info.get("normaliserad_effekt_np")

    actual_pace = "-"
    if dist_km > 0 and dur_min > 0 and act_sport == "lopning":
        actual_pace = format_pace((dur_min * 60) / dist_km) or "-"

    actual_power_str = "-"
    if avg_w:
        actual_power_str = f"{round(avg_w)} W" + (f" (NP {round(np_w)} W)" if np_w else "")

    return {
        "matched_day": planned_day["dag"] if planned_day else day_name,
        "planned_title": planned_day["titel"] if planned_day else "Oplanerat / Extra pass",
        "planned_zone": planned_day["zon"] if planned_day else "-",
        "planned_min": planned_day["minuter"] if planned_day else 0,
        "planned_target": planned_day["target_label"] if planned_day else "Ej i veckoplan",
        "planned_hr": planned_day.get("hr_label") or "-" if planned_day else "-",
        "actual_min": dur_min,
        "actual_power": actual_power_str,
        "actual_pace": actual_pace,
        "actual_hr": f"{round(avg_hr)} bpm" if avg_hr else "-",
    }


def apply_decision_rules(plan, state, biometrics, context_7d):
    """UPPGIFT 3: DETERMINISTISKA BESLUTSREGLER (Autoreglering vid behov)."""
    if not plan or not plan.get("dagar"):
        return plan, []

    rules_cfg = state.get("decision_rules_config") or {
        "sleep_7d_min_h": 6.0,
        "sleep_last_night_min_h": 5.0,
        "body_battery_min": 30,
        "acwr_max": 1.30,
    }
    hs = state.get("health_status") or {"level": "green", "note": "", "body_part": ""}
    health_level = hs.get("level", "green")
    health_note = (hs.get("note") or "").lower()
    body_part = (hs.get("body_part") or "").lower()

    today_idx = now_local().weekday()
    today_name = DAYS_SV[today_idx]
    adjustments = []

    sleep_7d = biometrics.get("somn_7d_snitt")
    sleep_last = biometrics.get("somn_timmar")
    hrv_unbalanced_2d = biometrics.get("hrv_obalanserad_2d", False)
    bb_morning = biometrics.get("body_battery_hogst") or biometrics.get("body_battery_nu")
    acwr = context_7d.get("acwr_kvot", 1.0)

    if health_level == "red":
        severe_keywords = ["feber", "bröst", "lung", "muskelvärk", "ont i halsen", "halsont", "infektion"]
        is_severe = any(k in health_note for k in severe_keywords) or not health_note
        for d in plan["dagar"]:
            if d["gren"] != "vila":
                old_desc = f"{d['dag']}s {d['titel']} ({d['zon']})"
                if is_severe:
                    d["gren"] = "vila"
                    d["zon"] = "Z1"
                    d["minuter"] = 0
                    d["titel"] = "Total träningsvila (Sjukdom)"
                    d["syfte"] = "Återhämtning och immunförsvar"
                    d["detaljer"] = "Ingen träning vid feber eller symtom i hals/bröst. Återgå först när du markerat Frisk."
                    adjustments.append(f"{old_desc} ströks helt: Sjuk/förkyld vald i appen.")
                else:
                    if d["zon"] in ["Z3", "Z4", "Z5"] or d["minuter"] > 45:
                        d["zon"] = "Z1"
                        d["minuter"] = min(d["minuter"], 40)
                        d["titel"] = f"Lätt rörlighet / {d['gren']} Z1"
                        d["detaljer"] = "Endast lätt Z1–Z2 vid lindrig snuva tills du väljer Frisk igen."
                        adjustments.append(f"{old_desc} blev {d['minuter']} min Z1: lindrig förkylning vald i appen.")
        return plan, adjustments

    if health_level == "orange":
        part_text = f"{body_part} {health_note}".strip()
        pause_run = any(k in part_text for k in ["vad", "baksida", "lår", "hälsena", "fot", "knä", "höft", "ben", ""])
        pause_bike = any(k in part_text for k in ["knä", "höft", "rygg", "handled", "nacke"])
        pause_swim = any(k in part_text for k in ["axel", "skuldra", "handled", "nacke"])

        for d in plan["dagar"]:
            if d["gren"] == "lopning" and pause_run:
                old_desc = f"{d['dag']}s {d['titel']}"
                d["gren"] = "sim"
                d["zon"] = "Z2"
                d["minuter"] = min(d["minuter"], 45)
                d["titel"] = "Alternativ simning + prehab"
                d["syfte"] = "Avlasta underkropp & behålla aerob bas"
                d["detaljer"] = f"Löpning pausad p.g.a. känning ({part_text or 'underkropp'}). Kör lugn simning + lätt prehab."
                adjustments.append(f"{old_desc} byttes mot 45 min simning Z2: skadekänning ({part_text or 'ben/vad'}).")
            elif d["gren"] == "styrka" and pause_run:
                old_desc = f"{d['dag']}s {d['titel']}"
                d["zon"] = "Z1"
                d["minuter"] = 35
                d["titel"] = "Överkropp, bål & lätt prehab"
                d["detaljer"] = "Tung benstyrka pausad p.g.a. skadekänning. Fokus på bål, överkropp och skonsam rörlighet."
                adjustments.append(f"{old_desc} ändrades till överkropp/prehab: skadekänning ({part_text or 'ben/vad'}).")
            elif d["gren"] == "cykel" and pause_bike and any(k in part_text for k in ["knä", "handled"]):
                old_desc = f"{d['dag']}s {d['titel']}"
                d["gren"] = "sim"
                d["zon"] = "Z2"
                d["minuter"] = 45
                d["titel"] = "Alternativ simning Z2"
                adjustments.append(f"{old_desc} byttes mot simning: skadekänning ({part_text}).")
            elif d["gren"] == "sim" and pause_swim:
                old_desc = f"{d['dag']}s {d['titel']}"
                d["gren"] = "cykel"
                d["zon"] = "Z2"
                d["minuter"] = 50
                d["titel"] = "Alternativ cykel Z2"
                adjustments.append(f"{old_desc} byttes mot cykel Z2: skadekänning ({part_text}).")

    if health_level == "yellow":
        for d in plan["dagar"]:
            if d["zon"] in ["Z4", "Z5"] and d["gren"] in ["cykel", "lopning", "sim"]:
                old_desc = f"{d['dag']}s {d['titel']} ({d['zon']})"
                d["zon"] = "Z2"
                d["minuter"] = min(d["minuter"], 60)
                d["titel"] = f"Lugn {d['gren']} Z2 (Återhämtning)"
                d["detaljer"] = "Intensitet sänkt till Z2 efter vald status Sliten / Hög stress."
                adjustments.append(f"{old_desc} blev {d['minuter']} min Z2: status Sliten/Stress vald i appen.")

    low_sleep_7d = sleep_7d is not None and sleep_7d < rules_cfg["sleep_7d_min_h"]
    low_sleep_night = sleep_last is not None and sleep_last < rules_cfg["sleep_last_night_min_h"]
    if low_sleep_7d or low_sleep_night:
        reason = f"sömn {sleep_7d} h i 7-dagarssnitt" if low_sleep_7d else f"sömn {sleep_last} h i natt"
        for d in plan["dagar"]:
            if d["dag"] == today_name:
                if d["zon"] in ["Z4", "Z5"] and d["gren"] in ["cykel", "lopning", "sim"]:
                    old_desc = f"{d['dag']}s {d['titel']} ({d['zon']})"
                    d["zon"] = "Z2"
                    d["minuter"] = min(d["minuter"], 60)
                    d["titel"] = f"Lugn {d['gren']} Z2"
                    d["detaljer"] = f"Intervallpass nedjusterat till Z2 ({reason})."
                    adjustments.append(f"{old_desc} blev {d['minuter']} min Z2: {reason}.")
                elif d["gren"] == "styrka":
                    old_desc = f"{d['dag']}s {d['titel']}"
                    d["gren"] = "vila"
                    d["minuter"] = 0
                    d["titel"] = "Vila & lätt rörlighet"
                    adjustments.append(f"{old_desc} ströks: {reason}.")

    if hrv_unbalanced_2d:
        for d in plan["dagar"]:
            if d["zon"] in ["Z4", "Z5"] and d["gren"] in ["cykel", "lopning", "sim"]:
                old_desc = f"{d['dag']}s {d['titel']} ({d['zon']})"
                d["zon"] = "Z2"
                d["minuter"] = min(d["minuter"], 60)
                d["titel"] = f"Aerob {d['gren']} Z2"
                d["detaljer"] = "Z4–Z5 pausat tills HRV-status är Balanserad igen."
                adjustments.append(f"{old_desc} blev {d['minuter']} min Z2: HRV obalanserad 2 dagar i rad.")

    if bb_morning is not None and bb_morning < rules_cfg["body_battery_min"]:
        for d in plan["dagar"]:
            if d["dag"] == today_name and d["gren"] != "vila":
                old_desc = f"{d['dag']}s {d['titel']} ({d['minuter']} min, {d['zon']})"
                if d["zon"] in ["Z3", "Z4", "Z5"]:
                    d["zon"] = "Z2"
                d["minuter"] = min(d["minuter"], 45)
                d["titel"] = f"Kort {d['gren']} Z2"
                d["detaljer"] = f"Kortare pass i max Z2 p.g.a. låg morgon-Body Battery ({bb_morning})."
                adjustments.append(f"{old_desc} kortades till {d['minuter']} min Z2: Body Battery {bb_morning} på morgonen.")

    if acwr > rules_cfg["acwr_max"]:
        for d in plan["dagar"][today_idx:]:
            if d["zon"] in ["Z4", "Z5"] and d["gren"] in ["cykel", "lopning", "sim"]:
                old_desc = f"{d['dag']}s {d['titel']} ({d['zon']})"
                d["zon"] = "Z2"
                d["titel"] = f"Kontrollerad {d['gren']} Z2"
                d["detaljer"] = f"Intensitet sänkt för att balansera akut belastning (ACWR {acwr})."
                adjustments.append(f"{old_desc} sänktes till Z2: belastningskvot {acwr} (>1,30).")
                break

    return plan, adjustments


def hydrate_and_validate_weekly_plan(raw_plan, zones, profile, studies, state=None, biometrics=None, context_7d=None):
    """Validerar veckoplanen, fyller i zoner, timmar, makros, inköpslista och Garmin-pass."""
    if not raw_plan or not isinstance(raw_plan, dict):
        return None

    days_input = raw_plan.get("dagar") or []
    by_day = {d.get("dag"): d for d in days_input if d.get("dag")}

    base_days = []
    for day_name in DAYS_SV:
        entry = by_day.get(day_name) or {}
        gren = str(entry.get("gren") or "vila").lower().strip()
        if gren not in ["cykel", "lopning", "sim", "styrka", "vila"]:
            gren = "vila"

        zon = str(entry.get("zon") or "Z1").upper().strip()
        if zon not in ["Z1", "Z2", "Z3", "Z4", "Z5"]:
            zon = "Z2"

        minuter = int(entry.get("minuter") or 0)
        if gren == "vila":
            minuter = 0
            zon = "Z1"

        meals = entry.get("maltider") or {}
        base_days.append({
            "dag": day_name,
            "gren": gren,
            "zon": zon,
            "minuter": minuter,
            "titel": sanitize_no_placeholders(entry.get("titel") or f"{gren.capitalize()} {minuter} min"),
            "syfte": sanitize_no_placeholders(entry.get("syfte") or "Aerob uppbyggnad"),
            "detaljer": sanitize_no_placeholders(entry.get("detaljer") or ""),
            "maltider": {
                "frukost": sanitize_no_placeholders(meals.get("frukost") or "Morgonshot + havregrynsgröt med ägg/keso"),
                "lunch": sanitize_no_placeholders(meals.get("lunch") or "Kyckling eller tonfisk med ris/potatis och grönsaker"),
                "mellanmal": sanitize_no_placeholders(meals.get("mellanmal") or "Kvarg med bär/banan"),
                "middag": sanitize_no_placeholders(meals.get("middag") or "Flankstek eller kyckling med potatis + kvällsfrukt"),
            },
        })

    temp_plan = {"dagar": base_days}
    adjustments = []
    if state is not None and biometrics is not None and context_7d is not None:
        temp_plan, adjustments = apply_decision_rules(temp_plan, state, biometrics, context_7d)

    hours_by_sport = {"sim": 0.0, "cykel": 0.0, "lopning": 0.0, "styrka": 0.0}
    total_minutes = 0
    low_intensity_minutes = 0
    hard_days_count = 0
    prev_day_hard = False
    validated_days = []

    for d in temp_plan["dagar"]:
        gren = d["gren"]
        zon = d["zon"]
        minuter = int(d["minuter"] or 0)

        is_hard = zon in ["Z4", "Z5"] and gren in ["cykel", "lopning", "sim"]
        if is_hard and prev_day_hard:
            zon = "Z2"
            is_hard = False
            adjustments.append(f"{d['dag']}s pass nedjusterades till Z2: regel mot två hårda dagar i rad.")

        prev_day_hard = is_hard
        if is_hard:
            hard_days_count += 1

        if minuter > 0:
            total_minutes += minuter
            if zon in ["Z1", "Z2"] or gren in ["sim", "styrka"]:
                low_intensity_minutes += minuter
            if gren in hours_by_sport:
                hours_by_sport[gren] += minuter / 60.0

        target_label = "Vila & återhämtning"
        hr_label = ""
        if gren == "cykel":
            z_info = zones["cykel"][zon]
            target_label = f"{zon} ({z_info['namn']}): {z_info['label']}"
        elif gren == "lopning":
            z_info = zones["lopning"][zon]
            target_label = f"{zon} ({z_info['namn']}): {z_info['pace_label']}"
            hr_label = z_info["hr_label"]
        elif gren == "sim":
            target_label = f"{zon}: Teknik & aerob uthållighet (ca {round(minuter * 42)} m)"
        elif gren == "styrka":
            target_label = "Styrka & bål/prehab (ej till utmattning)"

        weight = float(profile.get("weight_kg") or 82.5)
        if minuter >= 90 or is_hard:
            prot_g = round(weight * 1.9)
            carb_g = round(weight * 7.2)
        elif minuter >= 45:
            prot_g = round(weight * 1.7)
            carb_g = round(weight * 5.2)
        else:
            prot_g = round(weight * 1.5)
            carb_g = round(weight * 3.5)

        d["zon"] = zon
        d["target_label"] = target_label
        d["hr_label"] = hr_label
        d["macros"] = {"protein_g": prot_g, "kolhydrater_g": carb_g}
        d["garmin_workout"] = build_garmin_structured_workout(d, zones)
        validated_days.append(d)

    verified_study = None
    if studies and len(studies) > 0 and studies[0].get("pmid") and studies[0].get("lank"):
        s = studies[0]
        verified_study = {
            "pmid": s["pmid"],
            "titel": sanitize_no_placeholders(s["titel"]),
            "tidskrift": sanitize_no_placeholders(s["tidskrift"]),
            "lank": s["lank"],
            "insikt": sanitize_no_placeholders(raw_plan.get("forskningsinsikt") or ""),
        }

    goal_ctx = get_long_term_goal_context(profile)
    z1_z2_pct = round((low_intensity_minutes / total_minutes) * 100) if total_minutes > 0 else 100
    inkopslista = [sanitize_no_placeholders(item) for item in (raw_plan.get("inkopslista") or [])[:16]]
    if not inkopslista:
        inkopslista = [
            "Protein: Kycklingfilé, flankstek, tonfisk, ägg, keso, kvarg, vassleprotein",
            "Kolhydrater: Havregryn, basmatiris, potatis, pasta, bananer, honung",
            "Frukt & Grönt: Kiwi, apelsiner, bär, ingefära, citron, gurkmeja, grönsaker",
        ]

    return {
        "created_at": raw_plan.get("created_at") or now_local().isoformat(),
        "weeks_left": goal_ctx["veckor_kvar_till_start"],
        "phase": goal_ctx["aktuell_periodiseringsfas"],
        "ftp_watt": zones["baserad_pa_ftp_watt"],
        "ftp_date": zones["ftp_datum"],
        "lt_pace": zones["baserad_pa_troskelfart"],
        "lt_hr": zones["baserad_pa_lthr"],
        "fokus_punkter": [sanitize_no_placeholders(p) for p in (raw_plan.get("fokus_punkter") or [])[:3]],
        "rule_adjustments": list(dict.fromkeys(adjustments)),
        "summering": {
            "total_timmar": round(total_minutes / 60.0, 1),
            "timmar_per_gren": {k: round(v, 1) for k, v in hours_by_sport.items()},
            "z1_z2_andel_pct": z1_z2_pct,
            "antal_harda_pass": hard_days_count,
        },
        "dagar": validated_days,
        "inkopslista": inkopslista,
        "forskningsinsikt": verified_study,
        "ai_disclaimer": "AI-coacher (AI-Triathloncoach, AI-Fysioterapeut, AI-Nutritionist): Upplägget bygger på dina tröskelvärden och utgör inte medicinsk rådgivning.",
    }


def render_weekly_plan_telegram_html(plan):
    """Bygger en ren Telegram-HTML-sammanfattning direkt från den validerade JSON-planen."""
    if not plan:
        return "Ingen veckoplan tillgänglig."

    s = plan["summering"]
    lines = [
        f"<b>🏛️ AI-Expertrådets Veckoplan ({plan['weeks_left']} veckor kvar till IM)</b>",
        f"<i>Baserad på FTP {plan['ftp_watt']} W ({plan['ftp_date']}) & tröskelfart {plan['lt_pace']}</i>",
        f"<i>Total volym: {s['total_timmar']} h (Cykel {s['timmar_per_gren']['cykel']}h, Löp {s['timmar_per_gren']['lopning']}h, Sim {s['timmar_per_gren']['sim']}h, Styrka {s['timmar_per_gren']['styrka']}h)</i>\n",
    ]

    if plan.get("rule_adjustments"):
        lines.append("<b>🛡️ Automatiska regeljusteringar</b>")
        for adj in plan["rule_adjustments"]:
            lines.append(f"• {adj}")
        lines.append("")

    if plan.get("fokus_punkter"):
        lines.append("<b>🎯 Veckans Fokus</b>")
        for fp in plan["fokus_punkter"]:
            lines.append(f"• {fp}")
        lines.append("")

    lines.append("<b>📅 Träningsschema (Mån–Sön)</b>")
    for d in plan["dagar"]:
        if d["gren"] == "vila":
            lines.append(f"• <b>{d['dag']}:</b> Vila & återhämtning ({d['macros']['kolhydrater_g']}g kolh / {d['macros']['protein_g']}g prot)")
        else:
            lines.append(
                f"• <b>{d['dag']}:</b> {d['titel']} ({d['minuter']} min) – {d['target_label']} "
                f"<i>[{d['macros']['kolhydrater_g']}g kolh / {d['macros']['protein_g']}g prot]</i>"
            )

    study = plan.get("forskningsinsikt")
    if study and study.get("lank"):
        lines.append("")
        lines.append("<b>🔬 Veckans Forskningsinsikt</b>")
        lines.append(f"{study['insikt']} (<a href=\"{study['lank']}\">PubMed {study['pmid']}</a>)")

    return "\n".join(lines)


def build_today_from_single_source(state, biometrics):
    """UPPGIFT 6: KONTEXTMEDVETEN STARTSIDA (Före pass / Efter pass / Kväll)."""
    now = now_local()
    today_str = now.date().isoformat()
    today_idx = now.weekday()
    today_name = DAYS_SV[today_idx]
    tomorrow_name = DAYS_SV[(today_idx + 1) % 7]

    plan = state.get("structured_weekly_plan")
    if not plan:
        return None

    day_obj = next((d for d in plan.get("dagar", []) if d["dag"] == today_name), None)
    tomorrow_obj = next((d for d in plan.get("dagar", []) if d["dag"] == tomorrow_name), None)
    if not day_obj:
        return None

    latest_w = state.get("latest_post_workout") or {}
    workout_done_today = str(latest_w.get("time") or "").startswith(today_str)

    hour = now.hour
    if hour >= 20:
        context_mode = "evening"
        mode_label = "🌙 Kvällsläge – Förberedelse inför morgondagen"
    elif workout_done_today:
        context_mode = "post_workout"
        mode_label = "✅ Pass genomfört – Återhämtningsläge"
    else:
        context_mode = "pre_workout"
        mode_label = "⚡ Före pass – Dagens uppladdning"

    meals = day_obj.get("maltider") or {}
    if hour < 10:
        next_meal_title = "Nästa måltid: Frukost"
        next_meal_short = meals.get("frukost", "")
    elif hour < 14:
        next_meal_title = "Nästa måltid: Lunch"
        next_meal_short = meals.get("lunch", "")
    elif hour < 17:
        next_meal_title = "Nästa måltid: Mellanmål / Pre-pass"
        next_meal_short = meals.get("mellanmal", "")
    else:
        next_meal_title = "Nästa måltid: Middag & Kvällsmål"
        next_meal_short = meals.get("middag", "")

    hs = state.get("health_status") or {}
    readiness_badge = hs.get("label") or "🟢 Frisk & Körklar"

    if context_mode == "evening" and tomorrow_obj:
        if tomorrow_obj["gren"] == "vila":
            train_short = f"Imorgon ({tomorrow_name}): Vilodag – sikta på sänggående senast 22:30."
        else:
            bedtime = "21:45" if (tomorrow_obj["minuter"] >= 90 or tomorrow_obj["zon"] in ["Z4", "Z5"]) else "22:15"
            train_short = f"Imorgon ({tomorrow_name}): {tomorrow_obj['titel']} ({tomorrow_obj['minuter']} min) • Rekommenderad sängtid: {bedtime}"
    elif context_mode == "post_workout":
        train_short = f"Klar med {latest_w.get('name')} ({latest_w.get('duration_min')} min). Fokus nu: återhämtning & kolhydratpåfyllning."
    elif day_obj["gren"] == "vila":
        train_short = f"{day_obj['titel']} – fokus på återhämtning och sömn."
    else:
        train_short = f"{day_obj['titel']} ({day_obj['minuter']} min) • {day_obj['target_label']}"

    full_day_nutrition = (
        f"Dagens mål: {day_obj['macros']['kolhydrater_g']} g kolhydrater / {day_obj['macros']['protein_g']} g protein\n"
        f"• Frukost: {meals.get('frukost', '')}\n"
        f"• Lunch: {meals.get('lunch', '')}\n"
        f"• Mellanmål: {meals.get('mellanmal', '')}\n"
        f"• Middag: {meals.get('middag', '')}"
    )

    adjustments = plan.get("rule_adjustments") or []
    stress_avg = biometrics.get("dagstress_snitt")
    if adjustments:
        insight = adjustments[0]
    elif stress_avg and stress_avg > 45:
        insight = "Garmin visar förhöjd dagstress idag – lägg in 15 min skärmfri nedvarvning före passet eller läggdags."
    elif context_mode == "evening":
        insight = "Lägg fram träningskläder och blanda morgondagens sportdryck ikväll så blir morgonstarten friktionsfri."
    else:
        insight = f"Dagens pass ({day_obj['syfte']}) bygger direkt mot ditt nästa 6-veckors delmål."

    overview = {
        "date": today_str,
        "updated_time": now.strftime("%H:%M"),
        "meal_slot": hour // 4,
        "context_mode": context_mode,
        "mode_label": mode_label,
        "readiness_badge": readiness_badge,
        "rule_adjustments": adjustments,
        "training_short": train_short,
        "training_detail": f"Syfte: {day_obj['syfte']}\n{day_obj['detaljer']}".strip(),
        "garmin_workout": day_obj.get("garmin_workout"),
        "next_meal_title": next_meal_title,
        "next_meal_short": f"{next_meal_short} (Dagsmål: {day_obj['macros']['kolhydrater_g']}g kolh / {day_obj['macros']['protein_g']}g prot)",
        "full_day_nutrition": full_day_nutrition,
        "wise_insight": insight,
    }
    state["daily_overview"] = overview
    return overview


def get_garmin_client():
    """Loggar in på Garmin Connect och återanvänder sparade sessionstokens."""
    client = Garmin(GARMIN_EMAIL, GARMIN_PASSWORD)
    if os.path.exists(TOKEN_DIR):
        try:
            client.login(TOKEN_DIR)
            return client
        except Exception as e:
            print(f"Sparad Garmin-token ogiltig ({e}), loggar in på nytt...")

    client.login()
    client.client.dump(TOKEN_DIR)
    return client


def load_state():
    """Läser in tillstånd, atletprofil, mål, beslutsregler, passloggar och veckoplan."""
    today_str = now_local().date().isoformat()
    default_profile = {
        "ftp_watt": 225,
        "ftp_updated_at": today_str,
        "ftp_manual_lock": False,
        "lt_pace": "4:36 min/km",
        "lt_hr": 172,
        "lt_updated_at": today_str,
        "weight_kg": 82.5,
        "race_date": "2027-08-15",
        "goal_time": "12:00:00",
        "goal_ftp_6w": 233,
        "goal_lt_pace_6w": "4:32",
        "goal_swim_m_6w": 3000,
        "vo2_run": None,
        "vo2_bike": None,
    }
    default_rules = {
        "sleep_7d_min_h": 6.0,
        "sleep_last_night_min_h": 5.0,
        "body_battery_min": 30,
        "acwr_max": 1.30,
    }
    default_state = {
        "processed_ids": [],
        "last_telegram_update_id": 0,
        "athlete_feedback": [],
        "workout_logs": [],
        "macro_log": [],
        "athlete_profile": default_profile,
        "decision_rules_config": default_rules,
        "thresholds": None,
        "zone_tables": calculate_zone_tables(default_profile),
        "pmc_metrics": None,
        "health_status": {
            "level": "green",
            "label": "🟢 Frisk & Körklar",
            "note": "",
            "body_part": "",
            "updated_at": now_local().strftime("%Y-%m-%d %H:%M"),
        },
        "last_scheduled_runs": {},
        "raw_ai_weekly_plan": None,
        "structured_weekly_plan": None,
        "weekly_council_plan": None,
        "daily_overview": None,
        "latest_readiness": None,
        "latest_post_workout": None,
    }
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                default_state.update(data)
                merged_prof = default_profile.copy()
                merged_prof.update(data.get("athlete_profile") or {})
                default_state["athlete_profile"] = merged_prof
                merged_rules = default_rules.copy()
                merged_rules.update(data.get("decision_rules_config") or {})
                default_state["decision_rules_config"] = merged_rules
                default_state["zone_tables"] = calculate_zone_tables(merged_prof)
        except Exception as e:
            print(f"Varning: Kunde inte läsa {STATE_FILE}: {e}")
    return default_state


def save_state(state):
    """Sparar tillståndet i state.json och exporterar publik vy till dashboard_data.json."""
    state["processed_ids"] = list(dict.fromkeys(str(x) for x in state["processed_ids"]))[-30:]
    state["athlete_feedback"] = state.get("athlete_feedback", [])[-15:]
    state["workout_logs"] = state.get("workout_logs", [])[-15:]
    state["macro_log"] = state.get("macro_log", [])[-14:]
    state["updated_at"] = now_local().isoformat()

    prof = state.get("athlete_profile") or {}
    zones = calculate_zone_tables(prof)
    state["zone_tables"] = zones
    state["thresholds"] = {
        "ftp_watt": prof.get("ftp_watt"),
        "ftp_date": prof.get("ftp_updated_at"),
        "lt_pace": prof.get("lt_pace"),
        "lt_hr": prof.get("lt_hr"),
        "lt_date": prof.get("lt_updated_at"),
        "weight_kg": prof.get("weight_kg"),
        "race_date": prof.get("race_date"),
        "goal_time": prof.get("goal_time"),
        "goal_ftp_6w": prof.get("goal_ftp_6w"),
        "goal_lt_pace_6w": prof.get("goal_lt_pace_6w"),
        "goal_swim_m_6w": prof.get("goal_swim_m_6w"),
        "vo2_run": prof.get("vo2_run"),
        "vo2_bike": prof.get("vo2_bike"),
    }

    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)

    dashboard_payload = {
        "updated_at": state["updated_at"],
        "goal_context": get_long_term_goal_context(prof),
        "phase_roadmap": build_phase_roadmap(prof, zones),
        "health_status": state.get("health_status"),
        "decision_rules_config": state.get("decision_rules_config"),
        "thresholds": state["thresholds"],
        "zone_tables": zones,
        "pmc_metrics": state.get("pmc_metrics"),
        "workout_logs": state.get("workout_logs", [])[-8:],
        "structured_weekly_plan": state.get("structured_weekly_plan"),
        "daily_overview": state.get("daily_overview"),
        "latest_readiness": state.get("latest_readiness"),
        "latest_post_workout": state.get("latest_post_workout"),
        "weekly_council_plan": state.get("weekly_council_plan"),
        "athlete_feedback": state.get("athlete_feedback", [])[-6:],
        "macro_log": state.get("macro_log", [])[-7:],
    }
    with open(DASHBOARD_FILE, "w", encoding="utf-8") as f:
        json.dump(dashboard_payload, f, indent=2, ensure_ascii=False)


def apply_rpe_to_workout(state, act_id, rpe_val, ts):
    """UPPGIFT 4: RPE KOPPLAS TILL PASSET, BELASTNING = RPE × MINUTER."""
    logs = state.setdefault("workout_logs", [])
    target = None
    if act_id:
        target = next((w for w in logs if str(w.get("activity_id")) == str(act_id)), None)
    if not target and logs:
        target = logs[-1]

    if target:
        dur_min = float(target.get("duration_min") or 0)
        srpe_load = round(rpe_val * dur_min)
        target["rpe"] = rpe_val
        target["srpe_load"] = srpe_load
        target["rpe_logged_at"] = ts
        if (state.get("latest_post_workout") or {}).get("activity_id") == target.get("activity_id"):
            state["latest_post_workout"]["rpe"] = rpe_val
            state["latest_post_workout"]["srpe_load"] = srpe_load
        return f"RPE {rpe_val} sparat på {target.get('name')} ({round(dur_min)} min) → Belastning: {srpe_load} AU."
    return f"RPE {rpe_val} mottaget."


def parse_profile_update(state, text, ts):
    """Hanterar profil-, mål- och tröskeluppdateringar skickade från appen."""
    if text.startswith("[REGLER]"):
        cfg = state.setdefault("decision_rules_config", {})
        s7 = re.search(r"SOMN7=([\d.]+)", text)
        sn = re.search(r"SOMNN=([\d.]+)", text)
        bb = re.search(r"BB=(\d+)", text)
        ac = re.search(r"ACWR=([\d.]+)", text)
        if s7:
            cfg["sleep_7d_min_h"] = float(s7.group(1))
        if sn:
            cfg["sleep_last_night_min_h"] = float(sn.group(1))
        if bb:
            cfg["body_battery_min"] = int(bb.group(1))
        if ac:
            cfg["acwr_max"] = float(ac.group(1))
        return True

    if text.startswith("[MÅL]") or text.startswith("[MAL]"):
        prof = state.setdefault("athlete_profile", {})
        rd_m = re.search(r"LOPP=(\d{4}-\d{2}-\d{2})", text)
        if rd_m:
            prof["race_date"] = rd_m.group(1)
        gt_m = re.search(r"TID=(\d{1,2}:\d{2}(?::\d{2})?)", text)
        if gt_m:
            val = gt_m.group(1)
            prof["goal_time"] = val if len(val.split(":")) == 3 else f"{val}:00"
        gftp_m = re.search(r"DELFTP=(\d+)", text)
        if gftp_m:
            prof["goal_ftp_6w"] = int(gftp_m.group(1))
        glt_m = re.search(r"DELLT=(\d+:\d{2})", text)
        if glt_m:
            prof["goal_lt_pace_6w"] = glt_m.group(1)
        gsim_m = re.search(r"DELSIM=(\d+)", text)
        if gsim_m:
            prof["goal_swim_m_6w"] = int(gsim_m.group(1))
        return True

    if not text.startswith("[PROFIL]"):
        return False

    prof = state.setdefault("athlete_profile", {})
    today_str = ts[:10]
    changed = False

    ftp_m = re.search(r"FTP=(\d+)", text)
    if ftp_m:
        new_ftp = int(ftp_m.group(1))
        if 100 <= new_ftp <= 450:
            prof["ftp_watt"] = new_ftp
            prof["ftp_updated_at"] = today_str
            prof["ftp_manual_lock"] = True
            changed = True

    lt_m = re.search(r"LT=(\d+:\d{2})", text)
    if lt_m:
        prof["lt_pace"] = f"{lt_m.group(1)} min/km"
        prof["lt_updated_at"] = today_str
        changed = True

    lthr_m = re.search(r"LTHR=(\d+)", text)
    if lthr_m:
        prof["lt_hr"] = int(lthr_m.group(1))
        prof["lt_updated_at"] = today_str
        changed = True

    w_m = re.search(r"VIKT=([\d.]+)", text)
    if w_m:
        prof["weight_kg"] = float(w_m.group(1))
        changed = True

    rd_m = re.search(r"LOPP=(\d{4}-\d{2}-\d{2})", text)
    if rd_m:
        prof["race_date"] = rd_m.group(1)
        changed = True

    if changed:
        state["zone_tables"] = calculate_zone_tables(prof)
    return changed


def parse_health_status_update(state, text, ts):
    """Kontrollerar om ett inkommande meddelande uppdaterar det aktiva hälsotillståndet."""
    status_map = {
        "[HÄLSA:GREEN]": ("green", "🟢 Frisk & Körklar"),
        "[HÄLSA:YELLOW]": ("yellow", "🟡 Sliten / Hög mental stress"),
        "[HÄLSA:ORANGE]": ("orange", "🟠 Skadekänning / Rehabfokus"),
        "[HÄLSA:RED]": ("red", "🔴 Sjuk / Infektion"),
    }

    for tag, (lvl, lbl) in status_map.items():
        if text.startswith(tag):
            rest = text[len(tag):].strip()
            body_part = ""
            note = rest
            part_m = re.search(r"DEL=([^\s|]+)", rest)
            if part_m:
                body_part = part_m.group(1)
                note = rest.replace(part_m.group(0), "").strip()
            state["health_status"] = {
                "level": lvl,
                "label": lbl,
                "note": note,
                "body_part": body_part,
                "updated_at": ts,
            }
            return True

    lower_txt = text.lower()
    if any(w in lower_txt for w in ["helt frisk", "frisk igen", "känner mig 100%", "kroppen känns 100%"]):
        state["health_status"] = {
            "level": "green",
            "label": "🟢 Frisk & Körklar",
            "note": text,
            "body_part": "",
            "updated_at": ts,
        }
        return True
    if any(w in lower_txt for w in ["förkyld", "feber", "ont i halsen", "sjuk", "infektion"]):
        state["health_status"] = {
            "level": "red",
            "label": "🔴 Sjuk / Infektion",
            "note": text,
            "body_part": "",
            "updated_at": ts,
        }
        return True
    if any(w in lower_txt for w in ["skadekänning", "smärta i", "ont i vaden", "ont i baksida", "ont i höft", "känning vad"]):
        part = "vad/baksida" if ("vad" in lower_txt or "baksida" in lower_txt) else "underkropp"
        state["health_status"] = {
            "level": "orange",
            "label": "🟠 Skadekänning / Rehabfokus",
            "note": text,
            "body_part": part,
            "updated_at": ts,
        }
        return True

    return False


def parse_and_store_feedback_entry(state, text, timestamp_str):
    """Använder Gemini för att extrahera strukturerade makros/RPE ur fritextkommentarer."""
    prompt = f"""
    Extrahera eventuell strukturerad tränings- eller kostdata ur denna kommentar från en atlet.
    Kommentar: "{text}"
    Svara ENDAST med giltig JSON i exakt detta format (använd null om värdet saknas):
    {{
      "rpe": null,
      "protein_g": null,
      "kolhydrater_g": null,
      "kalorier_kcal": null,
      "kanning_omrade": null,
      "sammanfattning": "kort sammanfattning"
    }}
    """
    try:
        raw = call_gemini_agent(
            system_prompt="Du extraherar JSON ur tränings- och kostkommentarer.",
            user_prompt=prompt,
            temp=0.1,
        )
        json_match = re.search(r"\{.*\}", raw, re.DOTALL)
        if json_match:
            parsed = json.loads(json_match.group(0))
            if any(parsed.get(k) is not None for k in ["protein_g", "kolhydrater_g", "kalorier_kcal"]):
                state.setdefault("macro_log", []).append({
                    "datum": timestamp_str[:10],
                    "protein_g": parsed.get("protein_g"),
                    "kolhydrater_g": parsed.get("kolhydrater_g"),
                    "kalorier_kcal": parsed.get("kalorier_kcal"),
                })
            return parsed
    except Exception as e:
        print(f"Kunde inte parsa makros ur kommentar: {e}")
    return None


def fetch_telegram_feedback(state):
    """Hämtar RPE per pass, profil-/måländringar, hälsostatus och kommentarer från Telegram."""
    url = f"{TELEGRAM_API_BASE}/bot{TELEGRAM_BOT_TOKEN}/getUpdates"
    offset = state.get("last_telegram_update_id", 0) + 1
    params = {"offset": offset, "timeout": 5}

    try:
        res = requests.get(url, params=params, timeout=10)
        res.raise_for_status()
        updates = res.json().get("result", [])

        new_entries = []
        profile_changed = False
        max_update_id = state.get("last_telegram_update_id", 0)

        for upd in updates:
            upd_id = upd.get("update_id", 0)
            if upd_id > max_update_id:
                max_update_id = upd_id

            if "callback_query" in upd:
                cb = upd["callback_query"]
                cb_id = cb.get("id")
                chat_id = str(cb.get("message", {}).get("chat", {}).get("id", ""))
                data_val = cb.get("data", "")

                requests.post(
                    f"{TELEGRAM_API_BASE}/bot{TELEGRAM_BOT_TOKEN}/answerCallbackQuery",
                    json={"callback_query_id": cb_id, "text": f"Sparat: {data_val}"},
                    timeout=5,
                )

                if chat_id == str(TELEGRAM_CHAT_ID) and data_val:
                    ts = now_local().strftime("%Y-%m-%d %H:%M")
                    rpe_match = re.match(r"^\[RPE:([^\]]+)\]\s*(\d+(?:\.\d+)?)", data_val)
                    if rpe_match:
                        reply = apply_rpe_to_workout(state, rpe_match.group(1), float(rpe_match.group(2)), ts)
                        new_entries.append({"tidpunkt": ts, "kommentar": f"RPE {rpe_match.group(2)} på pass", "svar": reply})
                    else:
                        is_h = parse_health_status_update(state, data_val, ts)
                        reply = "Regelmotorn uppdaterade planen direkt." if is_h else "Mottaget på passet, vägs in vid nästa planering."
                        new_entries.append({"tidpunkt": ts, "kommentar": f"[Snabbval] {data_val}", "svar": reply})

            elif "message" in upd:
                msg = upd["message"]
                chat_id = str(msg.get("chat", {}).get("id", ""))
                text = msg.get("text", "").strip()

                if chat_id == str(TELEGRAM_CHAT_ID) and text and not text.startswith("/"):
                    msg_time = datetime.fromtimestamp(msg.get("date", 0), tz=LOCAL_TZ)
                    ts = msg_time.strftime("%Y-%m-%d %H:%M")

                    rpe_msg = re.match(r"^\[RPE:([^\]]+)\]\s*(\d+(?:\.\d+)?)", text)
                    if rpe_msg:
                        act_ref = None if rpe_msg.group(1) == "LATEST" else rpe_msg.group(1)
                        reply = apply_rpe_to_workout(state, act_ref, float(rpe_msg.group(2)), ts)
                        new_entries.append({"tidpunkt": ts, "kommentar": f"RPE {rpe_msg.group(2)}", "svar": reply})
                        continue

                    if parse_profile_update(state, text, ts):
                        profile_changed = True
                        new_entries.append({"tidpunkt": ts, "kommentar": text, "svar": "Mål, profil och zoner uppdaterade."})
                        continue

                    is_health = parse_health_status_update(state, text, ts)
                    structured = None if is_health else parse_and_store_feedback_entry(state, text, ts)
                    if structured and structured.get("rpe"):
                        reply = apply_rpe_to_workout(state, None, float(structured["rpe"]), ts)
                    else:
                        reply = "Regelmotorn anpassade veckan direkt efter din status." if is_health else "Mottaget och sparat i din profil – vägs in av coacherna."
                    new_entries.append({
                        "tidpunkt": ts,
                        "kommentar": text,
                        "strukturerad_data": structured,
                        "svar": reply,
                    })

        if max_update_id > state.get("last_telegram_update_id", 0):
            state["last_telegram_update_id"] = max_update_id

        if new_entries:
            print(f"Hämtade {len(new_entries)} nya uppdateringar från Telegram.")
            state.setdefault("athlete_feedback", []).extend(new_entries)

        return (len(new_entries) > 0 or profile_changed), profile_changed
    except Exception as e:
        print(f"Kunde inte hämta Telegram-feedback: {e}")
        return False, False


def get_long_term_goal_context(profile=None):
    """Beräknar veckor kvar till Ironman, fas och atletens verkliga kapacitetsbaslinje."""
    prof = profile or {}
    race_str = prof.get("race_date") or "2027-08-15"
    try:
        y, m, d = map(int, race_str.split("-"))
        race_date = datetime(y, m, d, tzinfo=LOCAL_TZ)
    except Exception:
        race_date = datetime(2027, 8, 15, tzinfo=LOCAL_TZ)

    days_left = (race_date - now_local()).days
    weeks_left = max(0, days_left // 7)

    if weeks_left > 23:
        phase = "Grundträning (Base): Jämn aerob bas, mitokondriell täthet, styrka och teknik/kadens."
    elif weeks_left > 11:
        phase = "Uppbyggnad (Build): Fokus på tröskelkapacitet, grenspesifik styrka och brick-pass."
    elif weeks_left > 3:
        phase = "Tävlingsförberedande (Peak): Fokus på tävlingsfart, energiintag i fart och långa nyckelpass."
    else:
        phase = "Nedtrappning (Taper): Sänkt volym, bibehållen intensitet och maximal återhämtning."

    return {
        "huvudmal": f"Fulldistans Ironman ({race_str}) – måltid under {prof.get('goal_time', '12:00:00')}",
        "delmal_6_veckor": {
            "ftp_watt": prof.get("goal_ftp_6w", 233),
            "troskelfart": prof.get("goal_lt_pace_6w", "4:32"),
            "sim_meter": prof.get("goal_swim_m_6w", 3000),
        },
        "veckor_kvar_till_start": weeks_left,
        "aktuell_periodiseringsfas": phase,
        "atletens_nuvarande_niva_och_struktur": {
            "fysisk_profil": f"31-årig man, ca {prof.get('weight_kg', 82.5)} kg, hög träningsvana och god grundkondition.",
            "nuvarande_kapacitet": {
                "lopning_zon_2": "Klarar upp till 2 timmar lugn zon 2-löpning som långpass.",
                "cykel_landsvag_zwift": "Kör landsväg ute och inomhus på Zwift/Rouvy (smart trainer); klarar 2–3 timmar uthållighet samt tröskel- och VO2max-pass.",
                "intervallkapacitet": "Van vid norska 4x4 och 4x8 VO2max-intervaller.",
                "simning": "Frisim i inomhusbassäng med bilateral andning och 2-takts benspark.",
                "styrka_och_ovrigt": "4–5 gympass/vecka (knäböj, rumänska marklyft, chins, bålstabilitet) samt fotboll.",
            },
            "onskad_veckovolym_och_passlangder": {
                "periodiseringsprincip": "Jämn, autoreglerad veckovolym (ej 3:1-viloveckor – regelmotorn sänker belastningen enbart när biometri/hälsa indikerar behov).",
                "total_veckovolym": "11–13,5 timmar/vecka totalt (varav 9–11 h sim/cykel/löp + 2–3 styrkepass à 45 min), 2–3 simpass, max 2 hårda pass/vecka, aldrig 2 hårda dagar i rad.",
                "langpass_cykel": "120–180 minuter.",
                "langpass_lopning": "90–120 minuter.",
                "distans_och_intervallpass": "50–75 minuter.",
                "simpass": "45–60 minuter.",
            },
        },
    }


def get_recent_pubmed_studies(days_back=90, max_results=6):
    """Forskaren: Hämtar och cachar RCT-studier och meta-analyser i 7 dagar."""
    if os.path.exists(PUBMED_CACHE_FILE):
        try:
            with open(PUBMED_CACHE_FILE, "r", encoding="utf-8") as f:
                cache = json.load(f)
                cached_time = datetime.fromisoformat(cache["cached_at"])
                if now_local() - cached_time < timedelta(days=7):
                    return cache["studies"]
        except Exception:
            pass

    today = now_local().date()
    start_date = (today - timedelta(days=days_back)).strftime("%Y/%m/%d")
    end_date = today.strftime("%Y/%m/%d")

    search_query = (
        '("triathlon"[Title/Abstract] OR "endurance training"[Title/Abstract] OR '
        '"cycling"[Title/Abstract] OR "distance running"[Title/Abstract]) AND '
        '("recovery"[Title/Abstract] OR "nutrition"[Title/Abstract] OR '
        '"HRV"[Title/Abstract] OR "carbohydrate"[Title/Abstract] OR "sleep"[Title/Abstract]) AND '
        '("Randomized Controlled Trial"[Publication Type] OR '
        '"Systematic Review"[Publication Type] OR "Meta-Analysis"[Publication Type])'
    )

    try:
        search_res = requests.get(
            f"{PUBMED_EUTILS_BASE}/esearch.fcgi",
            params={
                "db": "pubmed",
                "term": search_query,
                "retmode": "json",
                "retmax": max_results,
                "sort": "pub_date",
                "datetype": "pdat",
                "mindate": start_date,
                "maxdate": end_date,
            },
            timeout=15,
        )
        search_res.raise_for_status()
        id_list = search_res.json().get("esearchresult", {}).get("idlist", [])

        studies = []
        if id_list:
            fetch_res = requests.get(
                f"{PUBMED_EUTILS_BASE}/efetch.fcgi",
                params={"db": "pubmed", "id": ",".join(id_list), "retmode": "xml"},
                timeout=15,
            )
            fetch_res.raise_for_status()
            root = ET.fromstring(fetch_res.content)

            for article in root.findall(".//PubmedArticle"):
                pmid = article.findtext(".//PMID")
                title_el = article.find(".//ArticleTitle")
                title = "".join(title_el.itertext()) if title_el is not None else "Ingen titel"
                journal = article.findtext(".//Journal/Title") or "Okänd tidskrift"
                pub_year = article.findtext(".//JournalIssue/PubDate/Year") or str(today.year)
                abstract_texts = [
                    "".join(el.itertext()) for el in article.findall(".//Abstract/AbstractText")
                ]
                abstract = " ".join(abstract_texts).strip()

                studies.append({
                    "pmid": pmid,
                    "titel": title,
                    "tidskrift": journal,
                    "ar": pub_year,
                    "abstract": abstract[:1200] if abstract else "Inget abstract tillgängligt.",
                    "lank": f"{PUBMED_ARTICLE_BASE}/{pmid}/",
                })

        with open(PUBMED_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump({"cached_at": now_local().isoformat(), "studies": studies}, f, indent=2, ensure_ascii=False)

        return studies
    except Exception as e:
        print(f"PubMed-hämtning misslyckades: {e}")
        return []


def calculate_aerobic_decoupling(laps):
    """Räknar ut pulsdrift (Aerobic Decoupling %) mellan första och andra halvan."""
    valid_laps = [
        l for l in laps
        if (l.get("averageHR") or 0) > 80 and (l.get("duration") or 0) > 60
    ]
    if len(valid_laps) < 4:
        return None

    mid = len(valid_laps) // 2
    first_half = valid_laps[:mid]
    second_half = valid_laps[mid:]

    def half_efficiency(half):
        total_hr = sum(l["averageHR"] * l["duration"] for l in half)
        total_dur = sum(l["duration"] for l in half)
        avg_hr = total_hr / total_dur if total_dur else 0

        has_power = all((l.get("averagePower") or 0) > 0 for l in half)
        if has_power:
            avg_out = sum(l["averagePower"] * l["duration"] for l in half) / total_dur
            metric = "Watt/Puls"
        else:
            total_dist = sum(l.get("distance") or 0 for l in half)
            avg_out = (total_dist / total_dur) if total_dur else 0
            metric = "Hastighet/Puls"

        return (avg_out / avg_hr if avg_hr else 0), metric

    ef1, metric = half_efficiency(first_half)
    ef2, _ = half_efficiency(second_half)

    if ef1 <= 0:
        return None

    decoupling_pct = round(((ef1 - ef2) / ef1) * 100, 1)
    return {
        "pulsdrift_procent": decoupling_pct,
        "matmetod": metric,
        "status": "Stabil (<5%)" if decoupling_pct < 5.0 else "Hög drift (>=5%)",
    }


def fetch_detailed_activity(client, summary_act):
    """Hämtar djupgående biomekanik, varvtider/splits, pulsdrift och Garmins RPE."""
    act_id = str(summary_act.get("activityId"))
    details = {}
    splits_summary = []
    decoupling = None

    try:
        full_data = client.get_activity(act_id)
        details = full_data.get("summaryDTO", {})
    except Exception as e:
        print(f"Kunde inte hämta detaljdata för {act_id}: {e}")

    try:
        splits_data = client.get_activity_splits(act_id)
        laps = splits_data.get("lapDTOs", [])
        decoupling = calculate_aerobic_decoupling(laps)

        for idx, lap in enumerate(laps[:12], 1):
            splits_summary.append({
                "varv": idx,
                "distans_m": round(lap.get("distance") or 0),
                "tid_sek": round(lap.get("duration") or 0),
                "snittpuls": lap.get("averageHR"),
                "snittkadens": lap.get("averageRunCadence") or lap.get("averageBikeCadence"),
                "snitteffekt_w": lap.get("averagePower"),
                "markkontakt_ms": lap.get("groundContactTime"),
                "steglängd_cm": lap.get("strideLength"),
            })
    except Exception as e:
        print(f"Kunde inte hämta varvdata för {act_id}: {e}")

    return {
        "id": act_id,
        "namn": summary_act.get("activityName"),
        "typ": summary_act.get("activityType", {}).get("typeKey"),
        "starttid": summary_act.get("startTimeLocal"),
        "duration_min": round((details.get("duration") or summary_act.get("duration", 0)) / 60, 1),
        "distans_km": round((details.get("distance") or summary_act.get("distance", 0)) / 1000, 2),
        "hojdmeter_upp": details.get("elevationGain") or summary_act.get("elevationGain"),
        "garmin_egen_skattning": {
            "rpe": details.get("directWorkoutRpe"),
            "feel": details.get("directWorkoutFeel"),
        },
        "puls_och_drift": {
            "snitt": details.get("averageHR") or summary_act.get("averageHR"),
            "max": details.get("maxHR") or summary_act.get("maxHR"),
            "aerobic_decoupling": decoupling,
        },
        "lopdynamik": {
            "kadens_spm": details.get("averageRunCadence") or summary_act.get("averageRunningCadenceInStepsPerMinute"),
            "steglängd_cm": details.get("strideLength") or summary_act.get("avgStrideLength"),
            "markkontakttid_ms": details.get("groundContactTime") or summary_act.get("avgGroundContactTime"),
            "markkontakt_balans_pct": details.get("groundContactBalance") or summary_act.get("avgGroundContactBalance"),
            "vertikal_svangning_cm": details.get("verticalOscillation") or summary_act.get("avgVerticalOscillation"),
            "vertikal_kvot_pct": details.get("verticalRatio") or summary_act.get("avgVerticalRatio"),
            "lop_effekt_watt": details.get("averagePower") or summary_act.get("avgPower"),
        },
        "cykel_och_simning": {
            "snitteffekt_watt": details.get("averagePower") or summary_act.get("avgPower"),
            "normaliserad_effekt_np": details.get("normalizedPower") or summary_act.get("normPower"),
            "cykelkadens_rpm": details.get("averageBikeCadence") or summary_act.get("averageBikingCadenceInRevPerMinute"),
            "sim_swolf": details.get("averageSwolf") or summary_act.get("averageSwolf"),
            "sim_tag_per_min": details.get("averageSwimCadence") or summary_act.get("averageSwimCadenceInStrokesPerMinute"),
        },
        "belastning": {
            "kalorier": details.get("calories") or summary_act.get("calories"),
            "aerob_te": details.get("aerobicTrainingEffect") or summary_act.get("aerobicTrainingEffect"),
            "anaerob_te": details.get("anaerobicTrainingEffect") or summary_act.get("anaerobicTrainingEffect"),
            "traning_load": round(details.get("activityTrainingLoad") or summary_act.get("activityTrainingLoad") or 0, 1),
            "svettforlust_ml": details.get("waterEstimated") or summary_act.get("waterEstimated"),
        },
        "varv_och_splits": splits_summary,
    }


def fetch_daily_biometrics(client, state):
    """Hämtar 7-dagars sömnsnitt, 2-dagars HRV-trend, Body Battery, dagstress, FTP, tröskel och VO2max."""
    today = now_local().date()
    today_str = today.isoformat()
    prof = state.setdefault("athlete_profile", {})
    biometrics = {"datum": today_str}

    sleep_hours_list = []
    for offset in range(7):
        d_str = (today - timedelta(days=offset)).isoformat()
        try:
            s_data = client.get_sleep_data(d_str)
            s_sec = (s_data.get("dailySleepDTO") or {}).get("sleepTimeSeconds") or 0
            if s_sec > 0:
                h_val = round(s_sec / 3600, 1)
                sleep_hours_list.append(h_val)
                if offset == 0:
                    biometrics["somn_timmar"] = h_val
                    biometrics["somn_poang"] = (s_data.get("dailySleepDTO") or {}).get("sleepScores", {}).get("overall", {}).get("value")
                    biometrics["vilopuls"] = (s_data.get("dailySleepDTO") or {}).get("restingHeartRate")
        except Exception:
            continue

    if sleep_hours_list:
        biometrics["somn_7d_snitt"] = round(sum(sleep_hours_list) / len(sleep_hours_list), 1)

    hrv_statuses = []
    for offset in range(2):
        d_str = (today - timedelta(days=offset)).isoformat()
        try:
            hrv_data = client.get_hrv_data(d_str)
            hrv_sum = hrv_data.get("hrvSummary", {})
            st = str(hrv_sum.get("status") or "").upper()
            if st:
                hrv_statuses.append(st)
            if offset == 0:
                biometrics["hrv_natt_snitt"] = hrv_sum.get("lastNightAvg")
                biometrics["hrv_baslinje"] = hrv_sum.get("baseline", {})
                biometrics["hrv_status"] = hrv_sum.get("status")
        except Exception:
            continue

    biometrics["hrv_obalanserad_2d"] = (
        len(hrv_statuses) >= 2 and all(s in ["UNBALANCED", "LOW", "POOR"] for s in hrv_statuses[:2])
    )

    try:
        stats = client.get_user_summary(today_str)
        biometrics["body_battery_nu"] = stats.get("bodyBatteryMostRecentValue")
        biometrics["body_battery_hogst"] = stats.get("bodyBatteryHighestValue")
        biometrics["dagstress_snitt"] = stats.get("averageStressLevel")
        biometrics["dagstress_max"] = stats.get("maxStressLevel")
        biometrics["dagstress_fordelning_min"] = {
            "vila": round((stats.get("restStressDuration") or 0) / 60),
            "lag_stress": round((stats.get("lowStressDuration") or 0) / 60),
            "medel_stress": round((stats.get("mediumStressDuration") or 0) / 60),
            "hog_stress": round((stats.get("highStressDuration") or 0) / 60),
        }
    except Exception:
        pass

    try:
        stress_data = client.get_all_day_stress(today_str)
        if stress_data and "avgStressLevel" in stress_data:
            biometrics["dagstress_snitt"] = stress_data.get("avgStressLevel")
            biometrics["dagstress_max"] = stress_data.get("maxStressLevel")
    except Exception:
        pass

    try:
        lt_data = client.get_lactate_threshold()
        speed_mps = lt_data.get("speed_and_heart_rate", {}).get("speed")
        lthr_val = lt_data.get("speed_and_heart_rate", {}).get("heartRate")
        if lthr_val:
            prof["lt_hr"] = lthr_val
            prof["lt_updated_at"] = today_str
        if speed_mps and speed_mps > 0:
            if speed_mps < 1.0:
                speed_mps *= 10
            prof["lt_pace"] = format_pace(1000 / speed_mps)
            prof["lt_updated_at"] = today_str

        raw_ftp = lt_data.get("power", {}).get("functionalThresholdPower")
        if not prof.get("ftp_manual_lock") and raw_ftp and 150 <= raw_ftp <= 360:
            prof["ftp_watt"] = raw_ftp
            prof["ftp_updated_at"] = today_str
    except Exception:
        pass

    try:
        ts_data = client.get_training_status(today_str)
        vo2_map = ts_data.get("mostRecentVO2Max", {})
        if vo2_map:
            v_run = (vo2_map.get("generic") or {}).get("vo2MaxPreciseValue") or (vo2_map.get("generic") or {}).get("vo2MaxValue")
            v_bike = (vo2_map.get("cycling") or {}).get("vo2MaxPreciseValue") or (vo2_map.get("cycling") or {}).get("vo2MaxValue")
            if v_run:
                prof["vo2_run"] = v_run
            if v_bike:
                prof["vo2_bike"] = v_bike
    except Exception:
        pass

    biometrics["cykel_ftp_watt"] = prof.get("ftp_watt")
    biometrics["laktattroskel_tempo"] = prof.get("lt_pace")
    biometrics["laktattroskel_puls"] = prof.get("lt_hr")
    biometrics["vo2max_lopning"] = prof.get("vo2_run")
    biometrics["vo2max_cykel"] = prof.get("vo2_bike")
    return biometrics


def build_training_load_context(activities):
    """Beräknar 7d & 14d belastning (ACWR), volym per gren och neuromuskulära varningar."""
    now = now_local().replace(tzinfo=None)
    cutoff_7d = now - timedelta(days=7)
    cutoff_14d = now - timedelta(days=14)
    cutoff_48h = now - timedelta(hours=48)

    recent_7d = []
    prev_7d = []
    neuromuscular_alerts = []
    hours_by_sport = {"sim": 0.0, "cykel": 0.0, "lopning": 0.0, "styrka_ovrigt": 0.0}

    for act in activities:
        start_str = act.get("startTimeLocal")
        if not start_str:
            continue
        try:
            act_time = datetime.strptime(start_str[:19], "%Y-%m-%d %H:%M:%S")
            dur_h = (act.get("duration") or 0) / 3600
            type_key = act.get("activityType", {}).get("typeKey", "")

            if act_time >= cutoff_7d:
                recent_7d.append(act)
                if "swim" in type_key:
                    hours_by_sport["sim"] += dur_h
                elif "cycl" in type_key or "bik" in type_key:
                    hours_by_sport["cykel"] += dur_h
                elif "run" in type_key:
                    hours_by_sport["lopning"] += dur_h
                else:
                    hours_by_sport["styrka_ovrigt"] += dur_h

                if act_time >= cutoff_48h and any(k in type_key for k in ["strength", "soccer", "football"]):
                    neuromuscular_alerts.append(
                        f"{act.get('activityName')} ({type_key}) kördes {start_str[:16]} – hög muskulär belastning på ben/bål."
                    )
            elif act_time >= cutoff_14d:
                prev_7d.append(act)
        except ValueError:
            continue

    load_7d = sum(a.get("activityTrainingLoad") or 0 for a in recent_7d)
    load_prev_7d = sum(a.get("activityTrainingLoad") or 0 for a in prev_7d)
    acwr = round(load_7d / load_prev_7d, 2) if load_prev_7d > 0 else 1.0

    return {
        "antal_pass_7d": len(recent_7d),
        "total_tid_timmar_7d": round(sum(hours_by_sport.values()), 1),
        "timmar_per_gren_7d": {k: round(v, 1) for k, v in hours_by_sport.items()},
        "traning_load_7d": round(load_7d, 1),
        "traning_load_foregaende_7d": round(load_prev_7d, 1),
        "acwr_kvot": acwr,
        "neuromuskular_varning_48h": neuromuscular_alerts,
        "senaste_pass_historik": [
            {
                "namn": a.get("activityName"),
                "typ": a.get("activityType", {}).get("typeKey"),
                "starttid": a.get("startTimeLocal"),
                "duration_min": round((a.get("duration") or 0) / 60, 1),
                "load": round(a.get("activityTrainingLoad") or 0, 1),
            }
            for a in recent_7d[:6]
        ],
    }


def call_gemini_agent(system_prompt, user_prompt, temp=0.3):
    """Hjälpfunktion för att köra en specialistagent med robust retry och aktuella reservmodeller."""
    ai_client = genai.Client(api_key=GEMINI_API_KEY)
    models_to_try = [
        MODEL_NAME,
        "models/gemini-3.5-flash",
        "models/gemini-2.5-flash-lite",
    ]

    for model in models_to_try:
        for attempt in range(4):
            try:
                response = ai_client.models.generate_content(
                    model=model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=temp,
                    ),
                )
                return response.text.strip()
            except Exception as e:
                err_str = str(e)
                if "404" in err_str or "NOT_FOUND" in err_str:
                    print(f"Modell {model} finns ej ({e}), byter reservmodell...")
                    break
                if "503" in err_str or "429" in err_str or "UNAVAILABLE" in err_str:
                    wait_sec = 8 * (attempt + 1)
                    print(f"Modell {model} överbelastad, försöker igen om {wait_sec}s...")
                    time.sleep(wait_sec)
                else:
                    raise e
    raise RuntimeError("Alla Gemini-modeller är tillfälligt otillgängliga efter upprepade försök.")


def run_expert_council(biometrics, context_7d, studies, state):
    """Skapar veckans strukturerade grundplan med jämn, autoreglerad volym (11–13,5 h/v)."""
    print("Startar AI-Expertrådets veckomöte (Strukturerad JSON-planering)...")
    prof = state.get("athlete_profile") or {}
    zones = state.get("zone_tables") or calculate_zone_tables(prof)
    goal_ctx = get_long_term_goal_context(prof)

    base_data = json.dumps({
        "mal_och_kapacitetsprofil": goal_ctx,
        "aktivt_halsotillstand": state.get("health_status"),
        "kronisk_och_akut_belastning_pmc": (state.get("pmc_metrics") or {}).get("current"),
        "biometri": biometrics,
        "belastning_7d": context_7d,
        "utovarfeedback": state.get("athlete_feedback", [])[-6:],
        "forskning_pubmed": studies[:2],
    }, ensure_ascii=False)

    system_prompt = """
    Du är Ordförande i atletens AI-prestationsråd (AI-Triathloncoach, AI-Fysioterapeut, AI-Nutritionist, AI-Forskare).
    Skapa veckans grundplan som ENDAST giltig JSON i exakt detta format (inga markdown-block ```json):
    {
      "fokus_punkter": ["Kort punkt 1", "Kort punkt 2", "Kort punkt 3"],
      "forskningsinsikt": "1 konkret mening baserad på bifogad PubMed-studie (utan att hitta på eget PMID)",
      "inkopslista": ["Kategori: varor..."],
      "dagar": [
        {
          "dag": "Måndag",
          "gren": "sim",
          "zon": "Z2",
          "minuter": 50,
          "titel": "Frisim teknik & aerob bas",
          "syfte": "Teknik och vattenvana",
          "detaljer": "Uppvärmning 400m + teknikövningar + 1500m lugnt frisim med bilateral andning.",
          "maltider": {
            "frukost": "Morgonshot + havregrynsgröt med 2 ägg och bär",
            "lunch": "Kycklingfilé med ris och grönsaker",
            "mellanmal": "Keso/kvarg med banan",
            "middag": "Flankstek med ugnspotatis + 2 kiwi och apelsin"
          }
        }
      ]
    }

    STRIKTA REGLER:
    1. `dagar` MÅSTE innehålla exakt 7 objekt: "Måndag", "Tisdag", "Onsdag", "Torsdag", "Fredag", "Lördag", "Söndag".
    2. Tillåtna värden för `gren`: "cykel", "lopning", "sim", "styrka", "vila".
    3. Tillåtna värden för `zon`: "Z1", "Z2", "Z3", "Z4", "Z5".
    4. Skriv ALDRIG egna watt-, tempo- eller pulssiffror i `titel`, `syfte` eller `detaljer` – regelmotorn fyller i allt automatiskt!
    5. Veckostruktur & Volym (Jämn, autoreglerad belastning – INGEN 3:1-vilovecka):
       - Sikta på totalt 11–13,5 timmar/vecka (660–810 minuter totalt) när hälsostatus är grön: 9–11 timmar ren konditionsträning (sim/cykel/löp) + 2–3 styrkepass (à 45 min).
       - 2–3 simpass (45–60 min).
       - Max 2 hårda pass (Z4 eller Z5) per vecka, och ALDRIG två hårda dagar i rad.
       - 1 långpass cykel (120–180 min i Z2) och 1 långpass löpning (90–120 min i Z2).
       - Lägg inte tung benstyrka dagen före hård löpning.
    """

    raw = call_gemini_agent(system_prompt, f"Skapa veckans JSON-plan utifrån detta underlag:\n{base_data}", temp=0.25)
    json_match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not json_match:
        raise ValueError("Kunde inte tolka JSON från Expertrådet.")

    parsed_plan = json.loads(json_match.group(0))
    parsed_plan["created_at"] = now_local().isoformat()
    state["raw_ai_weekly_plan"] = parsed_plan

    validated_plan = hydrate_and_validate_weekly_plan(
        parsed_plan, zones, prof, studies, state=state, biometrics=biometrics, context_7d=context_7d
    )
    state["structured_weekly_plan"] = validated_plan

    summary_html = render_weekly_plan_telegram_html(validated_plan)
    state["weekly_council_plan"] = {
        "created_at": validated_plan["created_at"],
        "summary_html": summary_html,
    }
    return summary_html


def generate_daily_action_brief(slot_name, biometrics, context_7d, state):
    """Skapar korta Telegram-puffar direkt från `daily_overview` (en enda källa)."""
    overview = state.get("daily_overview") or build_today_from_single_source(state, biometrics) or {}
    adjustments = overview.get("rule_adjustments") or []
    adj_line = f"\n<i>Ändring: {adjustments[0]}</i>" if adjustments else ""

    if slot_name == "morning":
        msg = (
            f"<b>{overview.get('readiness_badge', '🟢 Redo')}</b>{adj_line}\n\n"
            f"<b>🎯 Dagens träning:</b> {overview.get('training_short', '')}\n"
            f"<b>🍽️ Frukost & bränsle:</b> {overview.get('next_meal_short', '')}\n"
            f"<b>💡 Dagens kloka insikt:</b> {overview.get('wise_insight', '')}"
        )
        state["latest_readiness"] = {
            "date": now_local().date().isoformat(),
            "html": msg,
        }
        return msg

    if slot_name == "lunch":
        return (
            f"<b>{overview.get('next_meal_title', 'Lunch')}</b>\n"
            f"{overview.get('next_meal_short', '')}\n\n"
            f"<i>Inför dagens pass: {overview.get('training_short', '')}</i>"
        )

    stress_avg = biometrics.get("dagstress_snitt")
    if stress_avg and stress_avg > 45:
        stress_tip = "Garmin visar hög dagstress idag – ta 15 min skärmfri andningsnedvarvning innan ombyte, eller kör kvällspasset lugnt i Z2."
    else:
        stress_tip = "Bra energiläge efter arbetsdagen – kör 5 min rörlighet för vader/höftböjare inför kvällspasset."

    return f"{stress_tip}\n\n<b>Kvällens fokus:</b> {overview.get('training_short', '')}"


def analyze_post_workout(current_activity, biometrics, context_7d, studies, state):
    """UPPGIFT 4: PASSANALYS PLAN MOT UTFALL + BIOMEKANIK & ÅTERHÄMTNING."""
    weekly_plan = (state.get("weekly_council_plan") or {}).get("summary_html", "")
    zones = state.get("zone_tables") or {}
    comparison = match_planned_vs_actual(current_activity, state)

    system_instruction = """
    Du är en kompromisslös, datadriven AI-elittränare och biomekaniker.
    Din uppgift:
    - Utgå från `plan_mot_utfall` för att bedöma om atleten höll rätt tid, zon och effekt/tempo jämfört med dagens plan.
    - Granska passets biomekanik (kadens, steglängd, markkontakttid, pulsdrift/aerobic decoupling, effektbalans) kritiskt.
    - Väg in aktivt hälsotillstånd, dagens Garmin-stress, belastningskvot (ACWR) samt styrka/fotboll senaste 48h.
    - Ge ett konkret återhämtningsbesked för resten av dagen.
    - Strikt Telegram-HTML (ENDAST <b>fetstil</b>, <i>kursiv</i>, <a href="URL">länk</a>). Max 260 ord uppdelat i:
      <b>🔍 Kritisk Pass- & Teknikanalys</b>
      <b>⚠️ Belastning, Stress & Skaderisk</b>
      <b>🥗 Återhämtning & Nästa Steg</b>
    """

    payload = {
        "plan_mot_utfall": comparison,
        "regelmotor_zontabell": zones,
        "aktivt_halsotillstand": state.get("health_status"),
        "pass_detaljer": current_activity,
        "atletens_feedback": state.get("athlete_feedback", [])[-3:],
        "biometri": biometrics,
        "belastning_7d": context_7d,
        "veckoplan": weekly_plan,
        "forskning": studies[:2],
    }

    result = call_gemini_agent(
        system_instruction,
        f"Granska detta pass kritiskt:\n{json.dumps(payload, indent=2, ensure_ascii=False)}",
        temp=0.3,
    )

    garmin_rpe = (current_activity.get("garmin_egen_skattning") or {}).get("rpe")
    dur_min = float(current_activity.get("duration_min") or 0)
    srpe_load = round(garmin_rpe * dur_min) if garmin_rpe else None

    workout_record = {
        "activity_id": current_activity["id"],
        "name": current_activity["namn"],
        "sport": current_activity["typ"],
        "time": current_activity["starttid"],
        "duration_min": dur_min,
        "garmin_load": (current_activity.get("belastning") or {}).get("traning_load"),
        "rpe": garmin_rpe,
        "srpe_load": srpe_load,
        "comparison": comparison,
        "html": result,
    }
    state.setdefault("workout_logs", []).append(workout_record)
    state["latest_post_workout"] = workout_record
    return result


def send_telegram_message(html_text, with_rpe_buttons=False, activity_id=None):
    """Skickar HTML-meddelande till Telegram, valfritt med RPE-knappar kopplade till specifikt pass."""
    url = f"{TELEGRAM_API_BASE}/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": html_text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }

    if with_rpe_buttons:
        act_tag = activity_id or "LATEST"
        payload["reply_markup"] = {
            "inline_keyboard": [
                [
                    {"text": "🟢 RPE 4 (Lätt)", "callback_data": f"[RPE:{act_tag}] 4"},
                    {"text": "🟡 RPE 6 (Medel)", "callback_data": f"[RPE:{act_tag}] 6"},
                    {"text": "🟠 RPE 8 (Hårt)", "callback_data": f"[RPE:{act_tag}] 8"},
                    {"text": "🔴 RPE 9 (Max)", "callback_data": f"[RPE:{act_tag}] 9"},
                ],
                [
                    {"text": "✅ Kroppen känns 100%", "callback_data": "[HÄLSA:GREEN] Kroppen känns 100%"},
                    {"text": "⚠️ Känning vad/baksida", "callback_data": "[HÄLSA:ORANGE] DEL=vad/baksida Känning i vad/baksida lår"},
                ],
            ]
        }

    response = requests.post(url, json=payload, timeout=15)

    if response.status_code == 400:
        plain_text = re.sub(r"<[^>]+>", "", html_text)
        fallback_payload = {
            "chat_id": TELEGRAM_CHAT_ID,
            "text": plain_text,
            "disable_web_page_preview": True,
        }
        requests.post(url, json=fallback_payload, timeout=15).raise_for_status()
        return

    response.raise_for_status()


def should_run_scheduled_slot(state, slot_key, target_hour, weekday_filter=None):
    """Kontrollerar om en schemalagd puff ska köras (med 2 timmars marginal för GitHub-köer)."""
    now = now_local()
    if weekday_filter is not None and now.weekday() != weekday_filter:
        return False
    if not (target_hour <= now.hour <= target_hour + 2):
        return False

    today_str = now.date().isoformat()
    last_ran = state.get("last_scheduled_runs", {}).get(slot_key)
    if last_ran == today_str:
        return False

    state.setdefault("last_scheduled_runs", {})[slot_key] = today_str
    return True


def main():
    now = now_local()
    print(f"[{now.strftime('%Y-%m-%d %H:%M')}] Startar Garmin OS...")
    state = load_state()

    prev_health = json.dumps(state.get("health_status"), sort_keys=True)
    prev_zones = json.dumps(state.get("zone_tables"), sort_keys=True)
    prev_adjustments = json.dumps((state.get("structured_weekly_plan") or {}).get("rule_adjustments") or [])

    state_changed, profile_changed = fetch_telegram_feedback(state)

    garmin = get_garmin_client()
    activities = garmin.get_activities(0, 80)
    biometrics = fetch_daily_biometrics(garmin, state)
    context_7d = build_training_load_context(activities or [])
    studies = get_recent_pubmed_studies(days_back=90, max_results=6)

    state["pmc_metrics"] = calculate_pmc_metrics(activities or [], state.get("workout_logs"))

    prof = state.get("athlete_profile") or {}
    state["zone_tables"] = calculate_zone_tables(prof)
    zones_changed = json.dumps(state["zone_tables"], sort_keys=True) != prev_zones
    health_shifted = json.dumps(state.get("health_status"), sort_keys=True) != prev_health

    if (
        should_run_scheduled_slot(state, "sunday_council", target_hour=19, weekday_filter=6)
        or not state.get("raw_ai_weekly_plan")
    ):
        council_html = run_expert_council(biometrics, context_7d, studies, state)
        send_telegram_message(council_html)
        state_changed = True
    else:
        recalculated = hydrate_and_validate_weekly_plan(
            state["raw_ai_weekly_plan"], state["zone_tables"], prof, studies,
            state=state, biometrics=biometrics, context_7d=context_7d
        )
        if recalculated:
            state["structured_weekly_plan"] = recalculated
            summary_html = render_weekly_plan_telegram_html(recalculated)
            state["weekly_council_plan"] = {
                "created_at": recalculated["created_at"],
                "summary_html": summary_html,
            }
            new_adj = json.dumps(recalculated.get("rule_adjustments") or [])
            if health_shifted or zones_changed or profile_changed or new_adj != prev_adjustments:
                prefix = "🛡️ <b>Regelmotorn har uppdaterat veckans plan</b>\n\n"
                send_telegram_message(prefix + summary_html)
            state_changed = True

    build_today_from_single_source(state, biometrics)
    state_changed = True

    if should_run_scheduled_slot(state, "morning_brief", target_hour=6):
        brief = generate_daily_action_brief("morning", biometrics, context_7d, state)
        send_telegram_message(f"☀️ <b>God morgon! Dagens översikt</b>\n\n{brief}")

    if should_run_scheduled_slot(state, "lunch_check", target_hour=11):
        lunch_msg = generate_daily_action_brief("lunch", biometrics, context_7d, state)
        send_telegram_message(f"🥗 <b>Lunch & Energi</b>\n\n{lunch_msg}")

    if should_run_scheduled_slot(state, "after_work", target_hour=16):
        aw_msg = generate_daily_action_brief("after_work", biometrics, context_7d, state)
        send_telegram_message(f"🧘 <b>Omställning & Förberedelse</b>\n\n{aw_msg}")

    processed_ids = set(str(x) for x in state.get("processed_ids", []))
    new_activities = [
        act for act in (activities or [])[:5] if str(act.get("activityId")) not in processed_ids
    ]
    new_activities.reverse()

    for act in new_activities:
        detailed_act = fetch_detailed_activity(garmin, act)
        act_id = detailed_act["id"]
        print(f"Analyserar pass {act_id}: {detailed_act['namn']}...")

        advice = analyze_post_workout(detailed_act, biometrics, context_7d, studies, state)
        header = f"🏅 <b>Passanalys: {detailed_act['namn']}</b>\n\n"
        footer = "\n\n<i>Hur kändes passet? Logga RPE (1–10) nedan:</i>"

        send_telegram_message(header + advice + footer, with_rpe_buttons=True, activity_id=act_id)

        state["processed_ids"].append(act_id)
        state["pmc_metrics"] = calculate_pmc_metrics(activities or [], state.get("workout_logs"))
        save_state(state)
        state_changed = False
        print(f"Analys skickad för pass {act_id}.")

    if state_changed:
        save_state(state)
        print("Tillstånd och dashboard_data.json uppdaterade.")
    else:
        print("Allt uppdaterat, inga nya händelser.")


if __name__ == "__main__":
    main()
