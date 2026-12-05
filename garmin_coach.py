import os
import json
import re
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
TOKEN_DIR = ".garmin_tokens"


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
    """Läser in lista över redan analyserade pass-ID:n."""
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return set(str(x) for x in data.get("processed_ids", []))
        except Exception as e:
            print(f"Varning: Kunde inte läsa {STATE_FILE}: {e}")
    return set()


def save_state(processed_ids):
    """Sparar de 30 senaste pass-ID:na för att hålla filen liten."""
    recent_ids = list(processed_ids)[-30:]
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump({"processed_ids": recent_ids, "updated_at": now_local().isoformat()}, f, indent=2)


def get_recent_pubmed_studies(days_back=90, max_results=5):
    """Hämtar och cachar högkvalitativa studier (RCT/Meta-analys) i 7 dagar."""
    if os.path.exists(PUBMED_CACHE_FILE):
        try:
            with open(PUBMED_CACHE_FILE, "r", encoding="utf-8") as f:
                cache = json.load(f)
                cached_time = datetime.fromisoformat(cache["cached_at"])
                if now_local() - cached_time < timedelta(days=7):
                    print("Använder cachade PubMed-studier.")
                    return cache["studies"]
        except Exception as e:
            print(f"PubMed-cache ogiltig ({e}), hämtar nytt...")

    print("Hämtar färska studier från PubMed API...")
    today = now_local().date()
    start_date = (today - timedelta(days=days_back)).strftime("%Y/%m/%d")
    end_date = today.strftime("%Y/%m/%d")

    search_query = (
        '("triathlon"[Title/Abstract] OR "endurance training"[Title/Abstract] OR '
        '"cycling"[Title/Abstract] OR "distance running"[Title/Abstract]) AND '
        '("recovery"[Title/Abstract] OR "nutrition"[Title/Abstract] OR '
        '"HRV"[Title/Abstract] OR "carbohydrate"[Title/Abstract] OR "glycogen"[Title/Abstract]) AND '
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
        print(f"Kunde inte uppdatera PubMed-cache: {e}")
        return []


def format_activity(act):
    """Strukturerar ett enskilt Garmin-pass."""
    return {
        "id": str(act.get("activityId")),
        "namn": act.get("activityName"),
        "typ": act.get("activityType", {}).get("typeKey"),
        "starttid": act.get("startTimeLocal"),
        "duration_min": round(act.get("duration", 0) / 60, 1),
        "distans_km": round(act.get("distance", 0) / 1000, 2),
        "snittpuls": act.get("averageHR"),
        "maxpuls": act.get("maxHR"),
        "snitteffekt_watt": act.get("avgPower"),
        "normaliserad_effekt_np": act.get("normPower"),
        "kalorier": act.get("calories"),
        "aerob_traningseffekt": act.get("aerobicTrainingEffect"),
        "anaerob_traningseffekt": act.get("anaerobicTrainingEffect"),
        "traning_load": round(act.get("activityTrainingLoad") or 0, 1),
    }


def fetch_daily_biometrics(client):
    """Hämtar dagens sömn, HRV, vilopuls och Body Battery i svensk tidszon."""
    today_str = now_local().date().isoformat()
    biometrics = {"datum": today_str, "varningar": []}

    try:
        sleep_data = client.get_sleep_data(today_str)
        sleep_dto = sleep_data.get("dailySleepDTO", {})
        biometrics["somn_timmar"] = round(sleep_dto.get("sleepTimeSeconds", 0) / 3600, 1)
        biometrics["somn_poang"] = sleep_dto.get("sleepScores", {}).get("overall", {}).get("value")
        biometrics["vilopuls"] = sleep_dto.get("restingHeartRate")
    except Exception as e:
        biometrics["varningar"].append(f"Sömndata ej tillgänglig: {e}")

    try:
        hrv_data = client.get_hrv_data(today_str)
        hrv_sum = hrv_data.get("hrvSummary", {})
        biometrics["hrv_natt_snitt"] = hrv_sum.get("lastNightAvg")
        biometrics["hrv_baslinje"] = hrv_sum.get("baseline", {})
        biometrics["hrv_status"] = hrv_sum.get("status")
    except Exception as e:
        biometrics["varningar"].append(f"HRV-data ej tillgänglig: {e}")

    try:
        stats = client.get_user_summary(today_str)
        biometrics["body_battery_nu"] = stats.get("bodyBatteryMostRecentValue")
        biometrics["body_battery_hogst"] = stats.get("bodyBatteryHighestValue")
    except Exception as e:
        biometrics["varningar"].append(f"Body Battery ej tillgänglig: {e}")

    return biometrics


def build_7day_context(activities):
    """Beräknar 7-dagars rullande träningsvolym och belastning."""
    cutoff = now_local().replace(tzinfo=None) - timedelta(days=7)
    recent_7d = []

    for act in activities:
        start_str = act.get("startTimeLocal")
        if not start_str:
            continue
        try:
            act_time = datetime.strptime(start_str[:19], "%Y-%m-%d %H:%M:%S")
            if act_time >= cutoff:
                recent_7d.append(act)
        except ValueError:
            continue

    total_min = sum(a.get("duration", 0) / 60 for a in recent_7d)
    total_load = sum(a.get("activityTrainingLoad") or 0 for a in recent_7d)

    return {
        "antal_pass_7d": len(recent_7d),
        "total_tid_timmar_7d": round(total_min / 60, 1),
        "total_traning_load_7d": round(total_load, 1),
        "senaste_pass_historik": [
            {
                "namn": a.get("activityName"),
                "typ": a.get("activityType", {}).get("typeKey"),
                "starttid": a.get("startTimeLocal"),
                "duration_min": round(a.get("duration", 0) / 60, 1),
                "load": round(a.get("activityTrainingLoad") or 0, 1),
            }
            for a in recent_7d[:6]
        ],
    }


def analyze_with_gemini(current_activity, biometrics, context_7d, studies):
    """Skickar komplett träningskontext och forskning till Gemini."""
    ai_client = genai.Client(api_key=GEMINI_API_KEY)

# Hämta automatiskt första tillgängliga Flash-modell som stöder textgenerering
available_models = [
    m.name for m in ai_client.models.list()
    if "flash" in m.name.lower() and "generateContent" in (m.supported_actions or [])
]
chosen_model = available_models[0] if available_models else "gemini-2.0-flash"
print(f"Använder Gemini-modell: {chosen_model}")

response = ai_client.models.generate_content(
    model=chosen_model,
    contents=prompt,
    config=types.GenerateContentConfig(
        system_instruction=system_instruction,
        tools=[{"google_search": {}}],
        temperature=0.3,
    ),
)
    system_instruction = """
    Du är en evidensbaserad elittränare och idrottsnutritionist för uthållighetsidrott.
    Atletens profil:
    - Tränar inför fulldistans Ironman (simning, landsvägscykling med effektmätare, löpning och styrka).
    - Dagligt proteinmål: ca 160 g (2 g/kg kroppsvikt).
    - Fokuserar på skadefrihet och smart belastningsstyrning (särskilt vader, baksida lår och ländrygg).

    Din uppgift:
    1. Analysera det aktuella passet i ljuset av:
       - Om det är ett dubbelpass/brick-pass (kolla starttiderna i 7-dagarshistoriken!).
       - Den ackumulerade 7-dagarsbelastningen och dagens sömn/HRV/Body Battery.
    2. Ge konkreta kost- och vätskeråd med ungefärliga gram kolhydrater, protein och natrium utifrån passets energiförbrukning och duration.
    3. Granska bifogade PubMed-studier (RCT/Meta-analyser). Använd en studie om den är relevant för dagens pass eller återhämtning; annars använd Google Search för att hitta aktuell idrottsforskning som stöder råden.
    4. Formatera svaret strikt med enkel HTML som Telegram stöder: använd ENDAST <b>fetstil</b>, <i>kursiv</i> och <a href="URL">länktext</a>. Använd INTE Markdown (inga ** eller # eller _).
    5. Håll svaret koncist (max 280 ord) uppdelat i:
       <b>📊 Pass & Belastning</b>
       <b>🔋 Återhämtning</b>
       <b>🥗 Kost & Vätska</b>
       <b>🔬 Forskningskoll</b>
    """

    payload = {
        "aktuellt_pass": current_activity,
        "dagsstatus_biometri": biometrics,
        "belastningskontext_7_dagar": context_7d,
        "pubmed_studier": studies,
    }

    prompt = f"Analysera detta träningspass:\n{json.dumps(payload, indent=2, ensure_ascii=False)}"

    response = ai_client.models.generate_content(
    model="gemini-flash-latest",
    contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=[{"google_search": {}}],
            temperature=0.3,
        ),
    )
    return response.text


def send_telegram_message(html_text):
    """Skickar HTML-formaterat meddelande till Telegram med fallback till ren text."""
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": html_text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    response = requests.post(url, json=payload, timeout=15)

    if response.status_code == 400:
        print(f"Telegram HTML-parsning misslyckades ({response.text}), skickar som ren text...")
        plain_text = re.sub(r"<[^>]+>", "", html_text)
        fallback_payload = {
            "chat_id": TELEGRAM_CHAT_ID,
            "text": plain_text,
            "disable_web_page_preview": True,
        }
        fallback_res = requests.post(url, json=fallback_payload, timeout=15)
        fallback_res.raise_for_status()
        return

    response.raise_for_status()


def main():
    print(f"[{now_local().strftime('%Y-%m-%d %H:%M')}] Ansluter till Garmin Connect...")
    garmin = get_garmin_client()

    # Hämta 20 senaste passen för att både fånga nya dubbelpass och bygga 7-dagarskontext
    activities = garmin.get_activities(0, 20)
    if not activities:
        print("Inga aktiviteter hittades.")
        return

    processed_ids = load_state()

    # Filtrera ut alla oanalyserade pass bland de 5 senaste och sortera äldst först (kronologiskt)
    new_activities = [
        act for act in activities[:5] if str(act.get("activityId")) not in processed_ids
    ]
    new_activities.reverse()

    if not new_activities:
        print("Inga nya träningspass att analysera.")
        return

    biometrics = fetch_daily_biometrics(garmin)
    context_7d = build_7day_context(activities)
    studies = get_recent_pubmed_studies(days_back=90, max_results=5)

    for act in new_activities:
        formatted_act = format_activity(act)
        act_id = formatted_act["id"]
        print(f"Analyserar pass {act_id}: {formatted_act['namn']}...")

        advice = analyze_with_gemini(formatted_act, biometrics, context_7d, studies)
        header = f"🏅 <b>Garmin Coach: {formatted_act['namn']}</b>\n\n"

        send_telegram_message(header + advice)

        # Spara direkt efter varje skickat meddelande så inget dubbelskickas vid avbrott
        processed_ids.add(act_id)
        save_state(processed_ids)
        print(f"Analys skickad och sparad för pass {act_id}.")


if __name__ == "__main__":
    main()
