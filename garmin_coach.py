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
    """Läser in tillstånd, historik, makrologg och aktuell veckoplan."""
    default_state = {
        "processed_ids": [],
        "last_telegram_update_id": 0,
        "athlete_feedback": [],
        "macro_log": [],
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
        "latest_readiness": state.get("latest_readiness"),
        "latest_post_workout": state.get("latest_post_workout"),
        "weekly_council_plan": state.get("weekly_council_plan"),
        "athlete_feedback": state.get("athlete_feedback", [])[-5:],
        "macro_log": state.get("macro_log", [])[-7:],
    }
    with open(DASHBOARD_FILE, "w", encoding="utf-8") as f:
        json.dump(dashboard_payload, f, indent=2, ensure_ascii=False)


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
    """Hämtar både fritext och knapptryckningar (callback_query) från Telegram."""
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
                    new_entries.append({"tidpunkt": ts, "kommentar": f"[Snabbval] {data_val}"})

            elif "message" in upd:
                msg = upd["message"]
                chat_id = str(msg.get("chat", {}).get("id", ""))
                text = msg.get("text", "").strip()

                if chat_id == str(TELEGRAM_CHAT_ID) and text and not text.startswith("/"):
                    msg_time = datetime.fromtimestamp(msg.get("date", 0), tz=LOCAL_TZ)
                    ts = msg_time.strftime("%Y-%m-%d %H:%M")
                    structured = parse_and_store_feedback_entry(state, text, ts)
                    new_entries.append({
                        "tidpunkt": ts,
                        "kommentar": text,
                        "strukturerad_data": structured,
                    })

        if max_update_id > state.get("last_telegram_update_id", 0):
            state["last_telegram_update_id"] = max_update_id

        if new_entries:
            print(f"Hämtade {len(new_entries)} nya feedback-svar från Telegram.")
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
                "Underdosera INTE passen. Atleten är redan van vid 2-timmars löppass, 2–3 timmars cykelpass "
                "och 4x4/4x8-intervaller. Dimensionera volymen enligt onskad_veckovolym_och_passlangder ovan "
                "och justera endast nedåt om HRV/sömn eller utövarens direkta feedback visar tydlig överbelastning."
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
