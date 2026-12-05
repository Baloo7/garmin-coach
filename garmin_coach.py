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


def now_local():
    return datetime.now(LOCAL_TZ)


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
    """Läser in tillstånd, historik, makrologg, hälsotillstånd och aktuell veckoplan."""
    default_state = {
        "processed_ids": [],
        "last_telegram_update_id": 0,
        "athlete_feedback": [],
        "macro_log": [],
        "thresholds": None,
        "health_status": {
            "level": "green",
            "label": "🟢 Frisk & Körklar",
            "note": "",
            "updated_at": now_local().strftime("%Y-%m-%d %H:%M"),
        },
        "last_scheduled_runs": {},
        "weekly_council_plan": None,
        "latest_readiness": None,
        "latest_post_workout": None,
    }
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                default_state.update(data)
        except Exception as e:
            print(f"Varning: Kunde inte läsa {STATE_FILE}: {e}")
    return default_state


def save_state(state):
    """Sparar tillståndet i state.json och exporterar publik vy till dashboard_data.json."""
    state["processed_ids"] = list(dict.fromkeys(str(x) for x in state["processed_ids"]))[-30:]
    state["athlete_feedback"] = state.get("athlete_feedback", [])[-15:]
    state["macro_log"] = state.get("macro_log", [])[-14:]
    state["updated_at"] = now_local().isoformat()

    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)

    dashboard_payload = {
        "updated_at": state["updated_at"],
        "goal_context": get_long_term_goal_context(),
        "health_status": state.get("health_status"),
        "thresholds": state.get("thresholds"),
        "latest_readiness": state.get("latest_readiness"),
        "latest_post_workout": state.get("latest_post_workout"),
        "weekly_council_plan": state.get("weekly_council_plan"),
        "athlete_feedback": state.get("athlete_feedback", [])[-5:],
        "macro_log": state.get("macro_log", [])[-7:],
    }
    with open(DASHBOARD_FILE, "w", encoding="utf-8") as f:
        json.dump(dashboard_payload, f, indent=2, ensure_ascii=False)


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
            note = text[len(tag):].strip()
            state["health_status"] = {
                "level": lvl,
                "label": lbl,
                "note": note,
                "updated_at": ts,
            }
            print(f"Uppdaterade aktivt hälsotillstånd till: {lbl} ({note})")
            return True

    lower_txt = text.lower()
    if any(w in lower_txt for w in ["helt frisk", "frisk igen", "känner mig 100%", "kroppen känns 100%"]):
        state["health_status"] = {
            "level": "green",
            "label": "🟢 Frisk & Körklar",
            "note": text,
            "updated_at": ts,
        }
        return True
    if any(w in lower_txt for w in ["förkyld", "feber", "ont i halsen", "sjuk", "infektion"]):
        state["health_status"] = {
            "level": "red",
            "label": "🔴 Sjuk / Infektion",
            "note": text,
            "updated_at": ts,
        }
        return True
    if any(w in lower_txt for w in ["skadekänning", "smärta i", "ont i vaden", "ont i baksida", "ont i höft"]):
        state["health_status"] = {
            "level": "orange",
            "label": "🟠 Skadekänning / Rehabfokus",
            "note": text,
            "updated_at": ts,
        }
        return True

    return False


def parse_and_store_feedback_entry(state, text, timestamp_str):
    """Använder Gemini för att extrahera strukturerade makros/RPE ur fritextkommentarer."""
    ai_client = genai.Client(api_key=GEMINI_API_KEY)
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
        res = ai_client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.1),
        )
        raw = res.text.strip()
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
    """Hämtar både fritext, hälsostatus och knapptryckningar från Telegram."""
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/getUpdates"
    offset = state.get("last_telegram_update_id", 0) + 1
    params = {"offset": offset, "timeout": 5}

    try:
        res = requests.get(url, params=params, timeout=10)
        res.raise_for_status()
        updates = res.json().get("result", [])

        new_entries = []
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
                    f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/answerCallbackQuery",
                    json={"callback_query_id": cb_id, "text": f"Sparat: {data_val}"},
                    timeout=5,
                )

                if chat_id == str(TELEGRAM_CHAT_ID) and data_val:
                    ts = now_local().strftime("%Y-%m-%d %H:%M")
                    parse_health_status_update(state, data_val, ts)
                    new_entries.append({"tidpunkt": ts, "kommentar": f"[Snabbval] {data_val}"})

            elif "message" in upd:
                msg = upd["message"]
                chat_id = str(msg.get("chat", {}).get("id", ""))
                text = msg.get("text", "").strip()

                if chat_id == str(TELEGRAM_CHAT_ID) and text and not text.startswith("/"):
                    msg_time = datetime.fromtimestamp(msg.get("date", 0), tz=LOCAL_TZ)
                    ts = msg_time.strftime("%Y-%m-%d %H:%M")
                    is_health = parse_health_status_update(state, text, ts)
                    structured = None if is_health else parse_and_store_feedback_entry(state, text, ts)
                    new_entries.append({
                        "tidpunkt": ts,
                        "kommentar": text,
                        "strukturerad_data": structured,
                    })

        if max_update_id > state.get("last_telegram_update_id", 0):
            state["last_telegram_update_id"] = max_update_id

        if new_entries:
            print(f"Hämtade {len(new_entries)} nya uppdateringar från Telegram.")
            state.setdefault("athlete_feedback", []).extend(new_entries)

        return len(new_entries) > 0
    except Exception as e:
        print(f"Kunde inte hämta Telegram-feedback: {e}")
        return False


def get_long_term_goal_context():
    """Beräknar veckor kvar till Ironman i augusti 2027, fas och atletens verkliga kapacitetsbaslinje."""
    race_date = datetime(2027, 8, 15, tzinfo=LOCAL_TZ)
    days_left = (race_date - now_local()).days
    weeks_left = max(0, days_left // 7)

    if weeks_left > 24:
        phase = "Grundträning (Base): Fokus på aerob bas, mitokondriell täthet, styrka och teknik/kadens."
    elif weeks_left > 12:
        phase = "Uppbyggnad (Build): Fokus på tröskelkapacitet, grenspesifik styrka och brick-pass."
    elif weeks_left > 3:
        phase = "Tävlingsförberedande (Peak): Fokus på tävlingsfart, energiintag i fart och långa nyckelpass."
    else:
        phase = "Formtoppning (Taper): Sänkt volym, bibehållen intensitet och maximal återhämtning."

    return {
        "huvudmal": "Fulldistans Ironman i augusti 2027 – måltid under 12:00:00",
        "riktvarden_sub_12": {
            "simning_3_8km": "1:10–1:15 (1:50–1:58/100m)",
            "cykel_180km": "5:35–5:50 (31–32 km/h, NP ~0.68–0.72 IF)",
            "lopning_42_2km": "4:25–4:45 (6:15–6:45 min/km)",
        },
        "veckor_kvar_till_start": weeks_left,
        "aktuell_periodiseringsfas": phase,
        "atletens_nuvarande_niva_och_struktur": {
            "fysisk_profil": "31-årig man, ca 82–83 kg, hög träningsvana och god grundkondition.",
            "nuvarande_kapacitet": {
                "lopning_zon_2": "Klarar upp till 2 timmar lugn zon 2-löpning som långpass.",
                "cykel_landsvag_zwift": "Kör landsväg ute och inomhus på Zwift/Rouvy (smart trainer); klarar 2–3 timmar uthållighet samt tröskel- och VO2max-pass.",
                "intervallkapacitet": "Van vid norska 4x4 och 4x8 VO2max-intervaller.",
                "simning": "Frisim i inomhusbassäng med bilateral andning och 2-takts benspark.",
                "styrka_och_ovrigt": "4–5 gympass/vecka (knäböj, rumänska marklyft, chins, bålstabilitet) samt fotboll.",
            },
            "onskad_veckovolym_och_passlangder": {
                "total_veckovolym": "Ca 10–13 timmar/vecka totalt (inkl. styrka).",
                "langpass_cykel": "90–180 minuter.",
                "langpass_lopning": "75–120 minuter.",
                "distans_och_intervallpass": "45–75 minuter.",
                "simpass": "45–60 minuter (ca 2000–3000 m).",
            },
            "instruktion_till_radet": (
                "Underdosera INTE passen när hälsostatus är grön. Atleten är redan van vid 2-timmars löppass, "
                "2–3 timmars cykelpass och 4x4/4x8-intervaller. Dimensionera volymen enligt onskad_veckovolym_och_passlangder, "
                "använd atletens faktiska FTP och laktattröskeltempo för exakta zonmål, men anpassa omedelbart "
                "om aktivt hälsotillstånd (health_status) är gult/orange/rött eller om HRV/dagstress indikerar överbelastning."
            ),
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
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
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
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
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
                    "lank": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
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


def fetch_daily_biometrics(client):
    """Hämtar dagens sömn, HRV, vilopuls, Body Battery, dagstress, FTP, laktattröskel och VO2max."""
    today_str = now_local().date().isoformat()
    biometrics = {"datum": today_str}

    try:
        sleep_data = client.get_sleep_data(today_str)
        sleep_dto = sleep_data.get("dailySleepDTO", {})
        biometrics["somn_timmar"] = round(sleep_dto.get("sleepTimeSeconds", 0) / 3600, 1)
        biometrics["somn_poang"] = sleep_dto.get("sleepScores", {}).get("overall", {}).get("value")
        biometrics["vilopuls"] = sleep_dto.get("restingHeartRate")
    except Exception:
        pass

    try:
        hrv_data = client.get_hrv_data(today_str)
        hrv_sum = hrv_data.get("hrvSummary", {})
        biometrics["hrv_natt_snitt"] = hrv_sum.get("lastNightAvg")
        biometrics["hrv_baslinje"] = hrv_sum.get("baseline", {})
        biometrics["hrv_status"] = hrv_sum.get("status")
    except Exception:
        pass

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
        biometrics["laktattroskel_puls"] = lt_data.get("speed_and_heart_rate", {}).get("heartRate")
        if speed_mps and speed_mps > 0:
            # Garmins API returnerar ibland hastighet i m/s * 0.1 (t.ex. 0.361 i stället för 3.61 m/s)
            if speed_mps < 1.0:
                speed_mps *= 10
            pace_sec_km = 1000 / speed_mps
            mins = int(pace_sec_km // 60)
            secs = int(pace_sec_km % 60)
            biometrics["laktattroskel_tempo"] = f"{mins}:{secs:02d} min/km"

        # Rimlighetsspärr för cykel-FTP så att löpeffekt (380–450W) inte misstas för cykel-FTP
        raw_ftp = lt_data.get("power", {}).get("functionalThresholdPower")
        if raw_ftp and 150 <= raw_ftp <= 360:
            biometrics["cykel_ftp_watt"] = raw_ftp
        else:
            biometrics["cykel_ftp_watt"] = 225  # Reserv-FTP tills cykel-FTP är satt i Garmin Connect
    except Exception:
        pass

    try:
        max_met = client.get_max_met(today_str)
        if max_met:
            biometrics["vo2max_lopning"] = max_met[0].get("generic", {}).get("vo2MaxPreciseValue")
            biometrics["vo2max_cykel"] = max_met[0].get("cycling", {}).get("vo2MaxPreciseValue")
    except Exception:
        pass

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
    """Hjälpfunktion för att köra en enskild specialistagent."""
    ai_client = genai.Client(api_key=GEMINI_API_KEY)
    response = ai_client.models.generate_content(
        model=MODEL_NAME,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temp,
        ),
    )
    return response.text.strip()


def run_expert_council(biometrics, context_7d, studies, state):
    """
    MULTI-AGENT EXPERTRÅD (Deliberation Loop):
    1. Triathloncoach + Fysioterapeut lägger träningsplanen utifrån kapacitet, tröskelvärden & aktivt hälsotillstånd.
    2. Sömnexpert + Nutritionist lägger återhämtning + periodiserad veckomatsedel (exakta gram kolhydrater + ~160 g protein/dag).
    3. Ordföranden (VD-rådet) väger samman allt till en 10/10-veckoplan.
    """
    print("Startar Expertrådets veckomöte (Multi-Agent Deliberation)...")
    base_data = json.dumps({
        "mal_och_kapacitetsprofil": get_long_term_goal_context(),
        "aktivt_halsotillstand": state.get("health_status"),
        "biometri_och_troskelvärden": biometrics,
        "belastning_7d": context_7d,
        "utovarfeedback": state.get("athlete_feedback", [])[-6:],
        "makrologg": state.get("macro_log", [])[-7:],
        "forskning_pubmed": studies[:3],
    }, ensure_ascii=False)

    coach_physio_draft = call_gemini_agent(
        system_prompt="""
        Ni är en dubbelpanel bestående av:
        1) En världsledande Triathloncoach (specialiserad på sub-12h Ironman och polariserad träning).
        2) En Idrottsfysioterapeut (specialiserad på löp- och cykelbiomekanik samt skadeprevention för vader, baksida lår, höftböjare och handleder).

        VIKTIGT OM HÄLSOTILLSTÅND & KAPACITET:
        - Kontrollera först `aktivt_halsotillstand`:
          * Om `level == "red"` (Sjuk/Infektion): Ordinerar total träningsvila och försiktig återgång först när atleten klarmarkerat sig.
          * Om `level == "orange"` (Skadekänning): Ersätt belastande löpning/benstyrka med skonsam alternativträning (sim/lätt cykel) och riktad prehab.
          * Om `level == "yellow"` (Sliten/Hög stress): Byt högintensiva intervaller mot lugn zon 2 och minska volymen ca 20–30%.
          * Om `level == "green"` (Frisk): Underdosera INTE! Atleten tränar ca 10–13 timmar/vecka, kör 2h zon 2-löpning, 2–3h cykel (Zwift/landsväg), 4x4/4x8 VO2max-intervaller och 4–5 gympass/vecka. Använd `cykel_ftp_watt` och `laktattroskel_tempo` för exakta zonmål i ett 7-dagars schema (Måndag–Söndag).
        """,
        user_prompt=f"Här är veckans underlag, hälsotillstånd, tröskelvärden och kapacitetsprofil:\n{base_data}",
    )
    time.sleep(2)

    nutrition_sleep_draft = call_gemini_agent(
        system_prompt="""
        Ni är en dubbelpanel bestående av:
        1) En Sömn- & Återhämtningsexpert (som även väger in `dagstress_snitt` och `dagstress_fordelning_min`).
        2) En Idrottsnutritionist för uthållighetsidrott.
        Atletens profil: 82–83 kg, tränar 10–13 h/vecka inför Ironman sub-12h.
        Makroregler (KRITISKT – styr kolhydraterna lika exakt som proteinet):
        - Protein: Jämnt basmål på ~160 g/dag (ca 2 g/kg) varje dag.
        - Kolhydrater (periodiseras strikt efter dagens pass i schemat och aktivt hälsotillstånd):
          * Vilodag / sjukdom / lätt pass: 3–4 g/kg (~250–330 g kolhydrater).
          * Normal träningsdag (60–90 min): 5–6 g/kg (~410–500 g kolhydrater).
          * Långpassdag (90–180 min) eller hårda intervaller: 7–8+ g/kg (~580–660 g kolhydrater, inkl. 60–80 g/h sportdryck/gel under passet).
        - Matpreferenser: morgonshot (varmt vatten/citron/honung/gurkmeja/ingefära/svartpeppar), havregryn, ägg, keso, kvarg, tonfisk, flankstek, kyckling, potatis/ris/pasta, vassleprotein och kvällsfrukt (kiwi, banan, apelsin).

        Bygg en FÄRDIG VECKOMATSEDEL (Måndag–Söndag) där varje dag inleds med dagens exakta målmakros (t.ex. "Mål: ~580g kolh / ~160g prot") följt av Frukost, Lunch, Pre/During-pass-energi, Mellanmål och Middag med ungefärliga gram kolhydrater per måltid. Lägg även till 2 konkreta sömn- och stresshanteringsrutiner för veckan.
        """,
        user_prompt=f"Underlag:\n{base_data}\n\nFöreslaget träningsschema:\n{coach_physio_draft}",
    )
    time.sleep(2)

    final_council_plan = call_gemini_agent(
        system_prompt="""
        Du är Ordförande i atletens prestationsråd (inspirerad av Stephen Seiler och Asker Jeukendrup).
        Din uppgift är att granska specialistteamets förslag och leverera en vattentät, glasklar 10/10-plan för kommande vecka.
        Regler:
        - Om hälsotillståndet är grönt: behåll fulla passlängder (90–180 min långpass cykel, 75–120 min långpass löp, 4x4/4x8-intervaller) och exakta watt-/tempomål utifrån FTP och laktattröskel. Om gult/orange/rött: spegla anpassningen tydligt.
        - I kostplanen: redovisa ALLTID dagens totala gram kolhydrater (250–660 g beroende på pass) + ~160 g protein samt kolhydratintag under långpass (g/h) för varje dag Mån–Sön.
        - INGET tekniskt babbel – översätt allt till tydliga, handlingsinriktade besked.
        - Strukturera svaret i ren Telegram-HTML (ENDAST <b>fetstil</b> och <i>kursiv</i>, inga # eller **):
          <b>🏛️ Expertrådets Veckoplan (Veckor kvar till IM: X)</b>
          <b>🎯 Veckans Fokus & Status</b> (3 korta punkter om varför veckan ser ut så här)
          <b>📅 Träningsschema (Mån–Sön)</b> (Kortfattat pass för pass med tydlig duration och intensitet/watt/tempo)
          <b>🍽️ Veckans Periodiserade Kostplan (Kolhydrater & ~160g Protein)</b> (Dag för dag med exakta gram kolhydrater + måltider)
          <b>🔬 Veckans Forskningsinsikt</b> (1 konkret tillämpning från PubMed)
        - Max 650 ord. Rakt på sak.
        """,
        user_prompt=f"Tränings- & Fysioförslag:\n{coach_physio_draft}\n\nKost- & Sömnförslag:\n{nutrition_sleep_draft}",
    )

    state["weekly_council_plan"] = {
        "created_at": now_local().isoformat(),
        "summary_html": final_council_plan,
        "raw_training_physio": coach_physio_draft,
        "raw_nutrition_sleep": nutrition_sleep_draft,
    }
    return final_council_plan


def generate_daily_action_brief(slot_name, biometrics, context_7d, state):
    """Skapar handlingsinriktade besked för Morgon (06:00), Lunch (11:00) eller Efter jobbet (16:00)."""
    weekly_plan = (state.get("weekly_council_plan") or {}).get("summary_html", "Ingen veckoplan genererad ännu.")
    weekday_sv = ["Måndag", "Tisdag", "Onsdag", "Torsdag", "Fredag", "Lördag", "Söndag"][now_local().weekday()]

    slot_instructions = {
        "morning": """
        Skapa en MORGONBRIEFING (kl 06:00).
        Regler:
        - Väg samman aktivt hälsotillstånd (`aktivt_halsotillstand`), sömn/HRV och gårdagens stress till dagens tydliga beredskapsstatus (Grön / Gul / Orange / Röd) UTAN att rada upp råa HRV- eller sömnpoängsiffror.
        - Ge dagens exakta träningsbesked (inkl. watt-/tempomål eller anpassning vid sjukdom/skada/slitenhet) och plocka ut dagens måltider + dagens totala gram kolhydrater & protein från veckans kostplan.
        - Om hälsotillståndet har varit gult/orange/rött i mer än 1 dag: ställ en kort kontrollfråga om hur kroppen känns idag.
        """,
        "lunch": """
        Skapa en LUNCH- & ENERGICHECK (kl 11:00).
        Regler:
        - Påminn om dagens lunch och dagens kolhydratmål (g) utifrån veckans kostplan samt ge en snabb vätske-/kolhydratjustering inför eftermiddagens eller kvällens pass (och väg in förmiddagens stressnivå om den är hög). Max 110 ord.
        """,
        "after_work": """
        Skapa en EFTER-JOBBET-OMSTÄLLNING (kl 16:00).
        Regler:
        - Granska `dagstress_snitt` och `dagstress_fordelning_min` från Garmin i bakgrunden:
          * Om dagstressen varit hög under arbetsdagen: ordinera 15 min skärmfri andningsnedvarvning innan ombyte eller sänk kvällspasset till lugn zon 2.
          * Om dagstressen varit låg/normal: ge en konkret uppladdnings- eller mobilitetsrutin (t.ex. vader/höftböjare) inför kvällspasset. Max 100 ord.
        """,
    }

    prompt = f"""
    Idag är det {weekday_sv} ({now_local().strftime('%Y-%m-%d %H:%M')}).
    Aktivt hälsotillstånd: {json.dumps(state.get('health_status'), ensure_ascii=False)}
    Atletens kapacitetsprofil: {json.dumps(get_long_term_goal_context()['atletens_nuvarande_niva_och_struktur'], ensure_ascii=False)}
    Biometri, dagstress & tröskelvärden (intern data för ditt beslut, skriv ej ut råa HRV/sömnsiffror): {json.dumps(biometrics, ensure_ascii=False)}
    7-dagars belastning: {json.dumps(context_7d, ensure_ascii=False)}
    Senaste feedback från atleten: {json.dumps(state.get('athlete_feedback', [])[-3:], ensure_ascii=False)}
    Veckans Expertrådsplan: {weekly_plan}
    """

    sys_prompt = f"""
    Du är atletens personliga PT och prestationscoach. Var exakt, handlingsinriktad och fri från flum.
    {slot_instructions[slot_name]}
    Använd strikt Telegram-HTML (ENDAST <b>fetstil</b> och <i>kursiv</i>, inga ** eller #).
    """

    result = call_gemini_agent(sys_prompt, prompt, temp=0.3)
    if slot_name == "morning":
        state["latest_readiness"] = {
            "date": now_local().date().isoformat(),
            "html": result,
        }
    return result


def analyze_post_workout(current_activity, biometrics, context_7d, studies, state):
    """Kritisk analys direkt efter avslutat pass, kalibrerad mot FTP, tröskel, dagstress och hälsostatus."""
    weekly_plan = (state.get("weekly_council_plan") or {}).get("summary_html", "")

    system_instruction = """
    Du är en kompromisslös, datadriven elittränare och biomekaniker.
    Atletens profil:
    - Mål: Fulldistans Ironman augusti 2027 (sub-12h). Hög träningsvana (klarar 2h löppass, 2–3h cykelpass, 4x4/4x8-intervaller, 4–5 gympass/v).
    - Känsliga områden: vader, baksida lår, höftböjare och handleder.

    Din uppgift:
    - Ge ALDRIG tomt beröm. Granska passets biomekanik (kadens, steglängd, markkontakttid, pulsdrift/aerobic decoupling, effektbalans) kritiskt.
    - Jämför passets effekt (watt/NP) och tempo direkt mot atletens FTP (`cykel_ftp_watt`) och laktattröskel (`laktattroskel_tempo` & `laktattroskel_puls`) för att bedöma Intensity Factor (IF) och zon-disciplin.
    - Väg in aktivt hälsotillstånd (`aktivt_halsotillstand`), dagens Garmin-stress (`dagstress_snitt`), 7-dagarsbelastning (ACWR) samt styrka/fotboll senaste 48h.
    - Ge ett konkret återhämtningsbesked för resten av dagen med exakta gram kolhydrater, protein och natrium utifrån dagens förbrukning och veckomenyn.
    - Strikt Telegram-HTML (ENDAST <b>fetstil</b>, <i>kursiv</i>, <a href="URL">länk</a>). Max 280 ord uppdelat i:
      <b>🔍 Kritisk Pass- & Teknikanalys</b>
      <b>⚠️ Belastning, Stress & Skaderisk</b>
      <b>🥗 Återhämtning & Nästa Steg</b>
    """

    payload = {
        "mal_och_kapacitet": get_long_term_goal_context(),
        "aktivt_halsotillstand": state.get("health_status"),
        "pass_detaljer": current_activity,
        "atletens_feedback": state.get("athlete_feedback", [])[-3:],
        "biometri_stress_och_troskelvärden": biometrics,
        "belastning_7d": context_7d,
        "veckoplan": weekly_plan,
        "forskning": studies[:2],
    }

    result = call_gemini_agent(
        system_instruction,
        f"Granska detta pass kritiskt:\n{json.dumps(payload, indent=2, ensure_ascii=False)}",
        temp=0.3,
    )
    state["latest_post_workout"] = {
        "activity_id": current_activity["id"],
        "name": current_activity["namn"],
        "time": current_activity["starttid"],
        "html": result,
    }
    return result


def send_telegram_message(html_text, with_rpe_buttons=False):
    """Skickar HTML-meddelande till Telegram, valfritt med klickbara RPE-knappar."""
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": html_text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }

    if with_rpe_buttons:
        payload["reply_markup"] = {
            "inline_keyboard": [
                [
                    {"text": "🟢 RPE 4–5 (Lätt)", "callback_data": "RPE 4-5 Lätt"},
                    {"text": "🟡 RPE 6–7 (Medel)", "callback_data": "RPE 6-7 Medel"},
                    {"text": "🔴 RPE 8–9 (Hårt)", "callback_data": "RPE 8-9 Hårt"},
                ],
                [
                    {"text": "✅ Kroppen känns 100%", "callback_data": "[HÄLSA:GREEN] Kroppen känns 100%"},
                    {"text": "⚠️ Känning vad/baksida", "callback_data": "[HÄLSA:ORANGE] Känning i vad/baksida lår"},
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
    """Kontrollerar om en schemalagd puff ska köras under innevarande timme."""
    now = now_local()
    if weekday_filter is not None and now.weekday() != weekday_filter:
        return False
    if now.hour != target_hour:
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

    prev_health_level = (state.get("health_status") or {}).get("level")
    state_changed = fetch_telegram_feedback(state)
    new_health_level = (state.get("health_status") or {}).get("level")

    garmin = get_garmin_client()
    activities = garmin.get_activities(0, 25)
    biometrics = fetch_daily_biometrics(garmin)
    context_7d = build_training_load_context(activities or [])
    studies = get_recent_pubmed_studies(days_back=90, max_results=6)

    # Uppdatera tröskelvärden i state så att de alltid visas i mobilappen
    new_thresholds = {
        "ftp_watt": biometrics.get("cykel_ftp_watt"),
        "lt_pace": biometrics.get("laktattroskel_tempo"),
        "lt_hr": biometrics.get("laktattroskel_puls"),
        "vo2_run": biometrics.get("vo2max_lopning"),
        "vo2_bike": biometrics.get("vo2max_cykel"),
    }
    if state.get("thresholds") != new_thresholds:
        state["thresholds"] = new_thresholds
        state_changed = True

    health_shifted = prev_health_level != new_health_level

    # Söndag kl 19:00 eller vid ändrat hälsotillstånd -> Expertrådets möte + Ny veckoplan
    if (
        should_run_scheduled_slot(state, "sunday_council", target_hour=19, weekday_filter=6)
        or not state.get("weekly_council_plan")
        or health_shifted
    ):
        council_html = run_expert_council(biometrics, context_7d, studies, state)
        prefix = "🔄 <b>Uppdaterad plan efter ändrat hälsotillstånd</b>\n\n" if health_shifted else ""
        send_telegram_message(prefix + council_html)
        state_changed = True

    # Morgonbriefing kl 06:00
    if should_run_scheduled_slot(state, "morning_brief", target_hour=6):
        brief = generate_daily_action_brief("morning", biometrics, context_7d, state)
        send_telegram_message(f"☀️ <b>God morgon! Dagens plan</b>\n\n{brief}")
        state_changed = True

    # Lunch- & energicheck kl 11:00
    if should_run_scheduled_slot(state, "lunch_check", target_hour=11):
        lunch_msg = generate_daily_action_brief("lunch", biometrics, context_7d, state)
        send_telegram_message(f"🥗 <b>Lunch & Energi</b>\n\n{lunch_msg}")
        state_changed = True

    # Efter-jobbet-omställning kl 16:00
    if should_run_scheduled_slot(state, "after_work", target_hour=16):
        aw_msg = generate_daily_action_brief("after_work", biometrics, context_7d, state)
        send_telegram_message(f"🧘 <b>Omställning & Förberedelse</b>\n\n{aw_msg}")
        state_changed = True

    # Kontrollera om nya träningspass har synkats från Garmin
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
        footer = "\n\n<i>Tryck på en snabbknapp nedan eller svara med eget kost-/känslointag:</i>"

        send_telegram_message(header + advice + footer, with_rpe_buttons=True)

        state["processed_ids"].append(act_id)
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
