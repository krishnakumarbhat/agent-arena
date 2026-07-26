#!/usr/bin/env python3
import argparse
import csv
import json
import os
import random
import re
import shlex
import shutil
import sqlite3
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, quote_plus, urlencode, urljoin, urlparse
from urllib.request import Request, urlopen

from selenium import webdriver
from selenium.common.exceptions import TimeoutException
from selenium.webdriver.chrome.options import Options as ChromeOptions
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from job_scoring_terms import ABORT_TERMS, CAUTION_TERMS, CAUTION_TERMS_BASE, PROCEED_TERMS

NON_JOB_URL_PATTERNS = [
    "/privacy",
    "/cookie",
    "/terms",
    "/tos",
    "/agreement",
    "/support",
    "/help",
    "/docs",
    "/developers",
    "facebook.com",
    "twitter.com",
    "linkedin.com/company",
    "legal@",
]


def env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def load_dotenv_file(path: Path) -> None:
    if not path.exists():
        return
    try:
        for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if not key:
                continue
            if key not in os.environ or not os.environ.get(key):
                os.environ[key] = value
    except Exception:
        pass

TARGET_SITES = [
    "careers.qualcomm.com",
    "qualcomm.eightfold.ai/careers",
    "nvidia.com/en-us/about/careers",
    "jobs.amd.com",
    "careers.intel.com",
    "arm.com/careers",
    "tenstorrent.com/careers",
    "cerebras.net/careers",
    "groq.com/careers",
    "openai.com/careers",
    "anthropic.com/careers",
    "deepmind.google/careers",
    "microsoft.com/en-us/research/careers",
    "careers.meta.com",
    "apple.com/jobs",
    "x.ai/careers",
    "mistral.ai/careers",
    "cohere.com/careers",
    "linkedin.com/jobs",
    "wellfound.com",
    "otta.com",
    "levels.fyi/jobs",
    "builtin.com",
    "naukri.com",
    "instahyre.com",
    "uplers.com",
    "upwork.com",
    "turing.com",
    "hired.com",
    "topcoder.com",
    "startup.jobs",
    "aijobs.net",
    "ycombinator.com/jobs",
    "huggingface.co/jobs",
    "workatastartup.com",
    "jobs.lever.co",
    "boards.greenhouse.io",
    "jobs.ashbyhq.com",
    "jobs.workable.com",
    "apply.workable.com",
    "bamboohr.com/jobs",
    "myworkdayjobs.com",
    "greenhouse.io",
    "lever.co",
    "ashbyhq.com",
    "smartrecruiters.com",
    "workable.com",
    "jobs.smartrecruiters.com",
    "careers.google.com",
    "jobs.netflix.com",
    "careers.snowflake.com",
    "careers.databricks.com",
    "jobs.bytedance.com",
    "careers.oracle.com",
    "careers.ibm.com",
    "jobs.cisco.com",
]

SEED_URLS = [
    "https://careers.qualcomm.com/careers",
    "https://deepmind.google/careers/",
    "https://www.microsoft.com/en-us/research/careers/",
    "https://aijobs.net/",
    "https://www.ycombinator.com/jobs",
    "https://startup.jobs/",
    "https://jobs.workable.com/",
    "https://apply.workable.com/huggingface/",
    "https://www.instahyre.com/",
    "https://www.uplers.com/jobs/",
    "https://www.naukri.com/",
    "https://www.upwork.com/",
    "https://www.turing.com/",
    "https://www.workatastartup.com/jobs",
    "https://jobs.lever.co/",
    "https://boards.greenhouse.io/",
    "https://jobs.ashbyhq.com/",
    "https://jobs.smartrecruiters.com/",
]

GOOGLE_DORK_QUERIES = [
    'site:jobs.lever.co "machine learning" (cuda OR pytorch OR distributed training)',
    'site:boards.greenhouse.io "machine learning" (research engineer OR ai engineer)',
    'site:jobs.ashbyhq.com "machine learning" (pytorch OR triton OR tensorrt)',
    'site:myworkdayjobs.com "machine learning" (cuda OR c++ OR quantization)',
    'site:jobs.smartrecruiters.com "machine learning" (distributed OR deepspeed OR fsdp)',
    '"research engineer" "on-device ai" (careers OR jobs)',
]

PROFILE_DATA = {
    "name": "Krishnakumar B",
    "linkedin": "linkedin.com/in/krishnakumarbb",
    "current_role": "Machine Learning Scientist & Researcher (AI Research Engineer at Aptiv)",
    "total_experience": "2+ years overall in ML/AI, with 5+ years programming in Python",
    "current_ctc": "12 LPA",
    "expected_ctc": "18+ LPA",
    "notice_period": "30 Days",
    "education": "B.Tech in Electronics & Communication, JSS STU, CGPA 8.2/10",
}


@dataclass
class Job:
    job_id: int
    url: str
    title: str
    company: str
    apply_link: str
    salary: str
    description: str
    score: float
    proceed_points: float
    caution_points: float
    abort_points: float
    decision: str
    top_hits: list[str]


def make_term_pattern(term: str) -> re.Pattern:
    escaped = re.escape(term)
    if re.fullmatch(r"[A-Za-z0-9_ ]+", term):
        return re.compile(r"\\b" + escaped + r"\\b", re.IGNORECASE)
    return re.compile(r"(?<!\\w)" + escaped + r"(?!\\w)", re.IGNORECASE)


def count_hits(text: str, terms: dict[str, float]):
    hits = {}
    for term, weight in terms.items():
        pattern = make_term_pattern(term)
        found = pattern.findall(text)
        if found:
            hits[term] = (len(found), weight)
    return hits


def count_caution_hits(text: str):
    words = set(re.findall(r"[a-zA-Z0-9+\-.#_]+", text.lower()))
    hits = {}
    for term in words:
        if len(term) < 2:
            continue
        weight = CAUTION_TERMS[term]
        if weight != 0.1:
            hits[term] = (1, weight)

    for phrase in CAUTION_TERMS_BASE:
        if " " in phrase:
            pattern = make_term_pattern(phrase)
            found = pattern.findall(text)
            if found:
                hits[phrase] = (len(found), CAUTION_TERMS_BASE[phrase])
    return hits


def score_text(text: str):
    abort_hits = count_hits(text, ABORT_TERMS)
    proceed_hits = count_hits(text, PROCEED_TERMS)
    caution_hits = count_caution_hits(text)

    abort_points = float(sum(c * w for c, w in abort_hits.values()))
    proceed_points = float(sum(c * w for c, w in proceed_hits.values()))
    caution_points = float(sum(c * w for c, w in caution_hits.values()))
    score = abort_points + proceed_points + caution_points

    decision = "PROCEED" if score > 10 else "CAUTION" if score > 0 else "ABORT"

    ranked_hits = []
    merged = {}
    merged.update(proceed_hits)
    merged.update(caution_hits)
    merged.update(abort_hits)
    for term, (count, weight) in merged.items():
        ranked_hits.append((term, count * weight))
    ranked_hits.sort(key=lambda x: abs(x[1]), reverse=True)
    top_hits = [f"{term}:{round(value, 2)}" for term, value in ranked_hits[:8]]

    return score, decision, proceed_points, caution_points, abort_points, top_hits


def is_target_url(url: str) -> bool:
    low = url.lower()
    return any(site in low for site in TARGET_SITES)


def looks_like_job_url(url: str) -> bool:
    low = url.lower()
    if any(pattern in low for pattern in NON_JOB_URL_PATTERNS):
        return False
    return low.startswith("http") and any(
        k in low
        for k in [
            "/job",
            "/jobs",
            "/career",
            "/careers",
            "opening",
            "position",
            "apply",
            "workdayjobs",
            "lever.co",
            "greenhouse.io",
        ]
    )


def load_urls_from_firefox_session(profile_dir: Path) -> list[str]:
    try:
        import lz4.block
    except Exception:
        return []

    files = [
        profile_dir / "sessionstore-backups" / "recovery.jsonlz4",
        profile_dir / "sessionstore-backups" / "recovery.baklz4",
        profile_dir / "sessionstore-backups" / "previous.jsonlz4",
    ]
    urls = []
    for path in files:
        if not path.exists():
            continue
        try:
            raw = path.read_bytes()
            if raw[:8] != b"mozLz40\x00":
                continue
            payload = lz4.block.decompress(raw[8:])
            data = json.loads(payload.decode("utf-8", errors="ignore"))
            for win in data.get("windows", []):
                for tab in win.get("tabs", []):
                    entries = tab.get("entries", [])
                    if entries:
                        url = entries[-1].get("url", "")
                        if is_target_url(url):
                            urls.append(url)
        except Exception:
            continue
    return list(dict.fromkeys(urls))


def load_urls_from_brave_profile(profile_dir: Path) -> list[str]:
    history_db = profile_dir / "History"
    if not history_db.exists():
        return []

    tmp = Path(tempfile.mkdtemp(prefix="brave_history_")) / "History"
    conn = None
    try:
        shutil.copy2(history_db, tmp)
        conn = sqlite3.connect(str(tmp))
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT url
            FROM urls
            WHERE url IS NOT NULL
            ORDER BY last_visit_time DESC
            LIMIT 10000
            """
        )
        rows = cursor.fetchall()
    except Exception:
        rows = []
    finally:
        try:
            if conn:
                conn.close()
        except Exception:
            pass
        try:
            tmp.unlink(missing_ok=True)
            tmp.parent.rmdir()
        except Exception:
            pass

    out = []
    seen = set()
    for (url,) in rows:
        if not isinstance(url, str):
            continue
        if url in seen:
            continue
        seen.add(url)
        if is_target_url(url) and looks_like_job_url(url):
            out.append(url)
    return out


def ddg_search_urls(query: str, max_results: int) -> list[str]:
    url = f"https://duckduckgo.com/html/?q={quote_plus(query)}"
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urlopen(req, timeout=20) as response:
            html = response.read().decode("utf-8", errors="ignore")
    except Exception:
        return []

    candidates = []
    for match in re.findall(r'href="(https?://[^"]+)"', html):
        parsed = urlparse(match)
        if "duckduckgo.com" in parsed.netloc:
            qs = parse_qs(parsed.query)
            if "uddg" in qs and qs["uddg"]:
                real = qs["uddg"][0]
                if real.startswith("http"):
                    candidates.append(real)
        else:
            candidates.append(match)

    out = []
    seen = set()
    for link in candidates:
        if link in seen:
            continue
        seen.add(link)
        if is_target_url(link):
            out.append(link)
        if len(out) >= max_results:
            break
    return out


def google_search_urls(query: str, max_results: int) -> list[str]:
    search_url = f"https://www.google.com/search?q={quote_plus(query)}&num=100&hl=en"
    req = Request(
        search_url,
        headers={
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0 Safari/537.36"
        },
    )
    try:
        with urlopen(req, timeout=20) as response:
            html = response.read().decode("utf-8", errors="ignore")
    except Exception:
        return []

    candidates = []
    for match in re.findall(r'href="/url\\?q=(https?://[^"&]+)', html):
        candidates.append(match)
    for match in re.findall(r'href="(https?://[^"#]+)"', html):
        candidates.append(match)

    out = []
    seen = set()
    for link in candidates:
        link = link.replace("&amp;", "&")
        if link in seen:
            continue
        seen.add(link)
        if is_target_url(link):
            out.append(link)
        if len(out) >= max_results:
            break
    return out


def discover_with_search() -> list[str]:
    queries = [
        "machine learning engineer cuda pytorch jobs",
        "distributed training fsdp ddp jobs",
        "quantization tensorrt triton jobs",
        "deepmind research engineer jobs",
        "qualcomm ai on-device jobs",
        "vllm deepspeed megatron jobs",
        "greenhouse machine learning jobs",
        "lever machine learning research jobs",
    ]
    discovered = []
    for query in queries:
        discovered.extend(ddg_search_urls(query, max_results=120))
        discovered.extend(google_search_urls(query, max_results=120))
        time.sleep(0.5)
    for query in GOOGLE_DORK_QUERIES:
        discovered.extend(google_search_urls(query, max_results=120))
        time.sleep(0.5)
    return list(dict.fromkeys(discovered))


def clone_profile(profile_dir: Path) -> Path:
    dst = Path(tempfile.mkdtemp(prefix="multi_jobs_profile_")) / "profile"
    ignore = shutil.ignore_patterns("lock", ".parentlock", "*.sqlite-wal", "*.sqlite-shm")
    shutil.copytree(profile_dir, dst, dirs_exist_ok=True, ignore=ignore)
    return dst


def _build_chrome_options(headless: bool, use_brave_profile: bool):
    options = ChromeOptions()
    if use_brave_profile:
        brave_binary = os.getenv("BRAVE_BINARY") or shutil.which("brave-browser") or shutil.which("brave") or shutil.which("chromium")
        if brave_binary:
            options.binary_location = brave_binary

        brave_user_data = Path(os.getenv("BRAVE_USER_DATA_DIR", "~/.config/BraveSoftware/Brave-Browser")).expanduser()
        brave_profile = os.getenv("BRAVE_PROFILE_DIR", "Profile 5")
        options.add_argument(f"--user-data-dir={str(brave_user_data)}")
        options.add_argument(f"--profile-directory={brave_profile}")

    if headless:
        options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-gpu")
    options.add_argument("--remote-debugging-port=9222")
    options.add_argument("--disable-background-networking")
    options.add_argument("--disable-features=Translate,OptimizationHints")
    return options


def create_driver(profile_dir: Optional[Path], headless: bool, page_timeout: int, browser: str, use_brave_profile: bool):
    browser = (browser or "chrome").lower().strip()
    if browser == "chrome":
        options = _build_chrome_options(headless=headless, use_brave_profile=use_brave_profile)
        try:
            driver = webdriver.Chrome(options=options)
        except Exception as exc:
            if use_brave_profile:
                print(f"WARN: Brave profile launch failed ({exc}); retrying with clean Chrome profile.")
                fallback = _build_chrome_options(headless=headless, use_brave_profile=False)
                driver = webdriver.Chrome(options=fallback)
            else:
                raise
    else:
        options = Options()
        if profile_dir is not None:
            options.profile = str(clone_profile(profile_dir))
        if headless:
            options.add_argument("-headless")
        driver = webdriver.Firefox(options=options)
    driver.set_page_load_timeout(page_timeout)
    return driver


def extract_text(driver: webdriver.Firefox) -> str:
    try:
        return driver.find_element(By.TAG_NAME, "body").text
    except Exception:
        return ""


def detect_captcha(text: str) -> bool:
    low = text.lower()
    return any(k in low for k in ["captcha", "i am not a robot", "verify you are human", "recaptcha", "hcaptcha"])


def get_title(driver: webdriver.Firefox) -> str:
    for selector in ["h1", "h2", "h3"]:
        elems = driver.find_elements(By.CSS_SELECTOR, selector)
        texts = [e.text.strip() for e in elems if e.text.strip()]
        if texts:
            return texts[0][:180]
    return (driver.title or "Unknown title")[:180]


def get_salary(text: str) -> str:
    patterns = [
        r"\b\d+\s*[-to]+\s*\d+\s*(LPA|lpa|lakhs?)\b",
        r"\b\$\s?\d+[kK]?\s*[-to]+\s*\$?\s?\d+[kK]?\b",
        r"\bSalary\b[^\n]{0,100}",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return m.group(0).strip()
    return "Not listed"


def get_company(url: str, text: str) -> str:
    host = urlparse(url).netloc.replace("www.", "")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in lines[:25]:
        if 1 <= len(ln.split()) <= 10 and "job" not in ln.lower():
            if any(k in ln.lower() for k in ["inc", "labs", "ai", "technologies", "private", "llc", "ltd", "corp", "gmbh"]):
                return ln[:100]
    return host


def collect_candidate_urls(driver: webdriver.Firefox, source_urls: list[str], max_pages: int, max_job_links: int) -> list[str]:
    found = []
    seen = set()

    def add(url: str):
        if not url or url in seen:
            return
        seen.add(url)
        if is_target_url(url) and looks_like_job_url(url):
            found.append(url)

    for idx, url in enumerate(source_urls[:max_pages], start=1):
        try:
            driver.get(url)
            WebDriverWait(driver, 16).until(lambda d: d.execute_script("return document.readyState") == "complete")
            add(driver.current_url)

            anchors = driver.find_elements(By.TAG_NAME, "a")
            for a in anchors:
                href = (a.get_attribute("href") or "").strip()
                if href and not href.startswith("http"):
                    href = urljoin(driver.current_url, href)
                if href and is_target_url(href) and looks_like_job_url(href):
                    add(href)
                    if len(found) >= max_job_links:
                        return list(dict.fromkeys(found))
        except Exception:
            continue

        if idx % 10 == 0:
            time.sleep(0.2)

    return list(dict.fromkeys(found))


def get_openclaw_command_prefix(args) -> list[str]:
    if args.openclaw_command:
        return shlex.split(args.openclaw_command)

    if args.openclaw_container:
        return ["docker", "exec", args.openclaw_container, "node", "/app/openclaw.mjs"]

    binary = shutil.which("openclaw")
    if binary:
        return [binary]

    local_candidates = [
        Path("/app/openclaw.mjs"),
        Path(__file__).resolve().parents[1] / "openclaw.mjs",
    ]
    for candidate in local_candidates:
        if candidate.exists() and candidate.is_file():
            if shutil.which("node"):
                return ["node", str(candidate)]
            return [str(candidate)]

    if shutil.which("docker"):
        try:
            probe = subprocess.run(
                ["docker", "ps", "--format", "{{.Names}}"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            names = {line.strip() for line in probe.stdout.splitlines() if line.strip()}
            if "openclaw_secure_agent" in names:
                return ["docker", "exec", "openclaw_secure_agent", "node", "/app/openclaw.mjs"]
        except Exception:
            pass

    return ["openclaw"]


def send_openclaw_message(args, channel: str, target: str, message: str) -> bool:
    prefix = get_openclaw_command_prefix(args)
    try:
        result = subprocess.run(
            prefix
            + [
                "message",
                "send",
                "--channel",
                channel,
                "--target",
                target,
                "--message",
                message,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        if result.stdout.strip():
            print(result.stdout.strip())
        return True
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or "").strip()
        if stderr:
            print(stderr)
        print(f"WARN: Message send failed on channel '{channel}': {exc}")
        if channel == "telegram":
            return send_telegram_via_bot_api(target, message)
        return False
    except Exception as exc:
        print(f"WARN: Message send failed on channel '{channel}': {exc}")
        if channel == "telegram":
            return send_telegram_via_bot_api(target, message)
        return False


def send_telegram_via_bot_api(target: str, message: str) -> bool:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        print("WARN: TELEGRAM_BOT_TOKEN missing, cannot fallback to Bot API.")
        return False

    api_url = f"https://api.telegram.org/bot{token}/sendMessage"
    data = urlencode({"chat_id": target, "text": message}).encode("utf-8")
    req = Request(api_url, data=data, headers={"Content-Type": "application/x-www-form-urlencoded"})
    try:
        with urlopen(req, timeout=25) as response:
            body = response.read().decode("utf-8", errors="ignore")
            if '"ok":true' in body:
                print("Telegram fallback send: OK")
                return True
    except Exception as exc:
        print(f"WARN: Telegram Bot API fallback failed: {exc}")
    return False


def ensure_telegram_channel(args) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        return
    prefix = get_openclaw_command_prefix(args)
    try:
        subprocess.run(prefix + ["channels", "add", "--channel", "telegram", "--token", token], check=False, capture_output=True, text=True, timeout=25)
    except Exception:
        pass


def send_whatsapp(target: str, message: str, args=None) -> bool:
    if args is None:
        args = argparse.Namespace(openclaw_command=None, openclaw_container=None)
    return send_openclaw_message(args, "whatsapp", target, message)


def send_whatsapp_web(driver: webdriver.Chrome, chat_name: str, message: str) -> bool:
    try:
        driver.get("https://web.whatsapp.com/")
        WebDriverWait(driver, 45).until(lambda d: d.execute_script("return document.readyState") == "complete")

        search = WebDriverWait(driver, 60).until(
            lambda d: d.find_element(By.XPATH, "//div[@contenteditable='true' and @data-tab='3'] | //div[@contenteditable='true' and @role='textbox']")
        )
        search.click()
        search.clear()
        search.send_keys(chat_name)
        time.sleep(1.2)

        chat = WebDriverWait(driver, 20).until(
            lambda d: d.find_element(By.XPATH, f"//span[@title={json.dumps(chat_name)}]")
        )
        chat.click()

        box = WebDriverWait(driver, 20).until(
            lambda d: d.find_element(By.XPATH, "//footer//div[@contenteditable='true' and @role='textbox']")
        )
        box.click()
        box.send_keys(message)
        send_btn = driver.find_element(By.XPATH, "//button[@aria-label='Send'] | //span[@data-icon='send']/ancestor::button")
        send_btn.click()
        return True
    except Exception as exc:
        print(f"WARN: WhatsApp Web fallback failed: {exc}")
        return False


def format_message(job: Job) -> str:
    short_desc = re.sub(r"\s+", " ", job.description)[:450]
    company_assessment = "Good fit" if job.proceed_points >= 20 and job.abort_points > -8 else "Needs manual validation"
    expectation = (
        "Expect role with core ML systems work (CUDA/PyTorch/distributed), compensation aligned to 18+ LPA target, "
        "and growth/education sponsorship if available."
    )
    return (
        f"✅ Match #{job.job_id}\n"
        f"Company: {job.company}\n"
        f"Title: {job.title}\n"
        f"Score: {round(job.score, 2)}\n"
        f"Salary: {job.salary}\n"
        f"Company check: {company_assessment}\n"
        f"Desc: {short_desc}\n"
        f"Expectation: {expectation}\n"
        f"Top hits: {', '.join(job.top_hits[:5])}\n"
        f"Apply link: {job.apply_link}\n"
        f"Apply command: apply {job.job_id}"
    )


def choose_gemini_model(args) -> Optional[str]:
    preferred_tokens = [
        "gemini-3.1-pro",
        "gemini-pro-3.1",
        "gemini 3.1 pro",
        "gemini-3-pro",
        "gemini-pro-3",
        "gemini 3 pro",
    ]
    fallback_tokens = [
        "gemini-3.1-flash",
        "gemini-flash-3.1",
        "gemini 3.1 flash",
        "gemini-3-flash",
        "gemini flash 3",
    ]

    try:
        prefix = get_openclaw_command_prefix(args)
        result = subprocess.run(
            prefix + ["models", "list"],
            check=True,
            capture_output=True,
            text=True,
            timeout=20,
        )
        lines = [ln.strip() for ln in result.stdout.splitlines() if ln.strip()]
    except Exception:
        return None

    lowered = [(line, line.lower()) for line in lines]
    for token in preferred_tokens:
        for original, low in lowered:
            if token in low:
                return original.split()[0]
    for token in fallback_tokens:
        for original, low in lowered:
            if token in low:
                return original.split()[0]
    return None


def llm_enrich_message(job: Job, gemini_model: Optional[str], args) -> str:
    description_snippet = re.sub(r"\s+", " ", job.description)[:1200]
    prompt = (
        "You are evaluating a core ML/research job fit. "
        "Return exactly 4 concise bullet points:\n"
        "1) Why this company/role may fit or not fit\n"
        "2) Expected interview focus areas\n"
        "3) Expected compensation/seniority risk\n"
        "4) One recommended next step\n\n"
        f"Job title: {job.title}\n"
        f"Company: {job.company}\n"
        f"Salary text: {job.salary}\n"
        f"Score: {job.score}\n"
        f"Top hits: {', '.join(job.top_hits[:8])}\n"
        f"Description snippet: {description_snippet}"
    )
    try:
        command = get_openclaw_command_prefix(args) + [
            "agent",
            "--agent",
            "main",
            "--thinking",
            "high",
        ]
        if gemini_model:
            command.extend(["--model", gemini_model])
        command.extend(["--message", prompt])
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=70,
        )
        text = result.stdout.strip()
        return text[:1800] if text else "LLM enrichment unavailable."
    except Exception:
        return "LLM enrichment unavailable."


def fill_generic_fields(driver: webdriver.Firefox):
    pairs = {
        "name": PROFILE_DATA["name"],
        "full name": PROFILE_DATA["name"],
        "linkedin": PROFILE_DATA["linkedin"],
        "experience": PROFILE_DATA["total_experience"],
        "current ctc": PROFILE_DATA["current_ctc"],
        "expected ctc": PROFILE_DATA["expected_ctc"],
        "notice": PROFILE_DATA["notice_period"],
        "education": PROFILE_DATA["education"],
        "current role": PROFILE_DATA["current_role"],
    }

    inputs = driver.find_elements(By.XPATH, "//input|//textarea")
    for inp in inputs:
        label_text = (
            (inp.get_attribute("aria-label") or "")
            + " "
            + (inp.get_attribute("name") or "")
            + " "
            + (inp.get_attribute("id") or "")
            + " "
            + (inp.get_attribute("placeholder") or "")
        ).lower()
        for key, value in pairs.items():
            if key in label_text:
                try:
                    inp.clear()
                except Exception:
                    pass
                try:
                    inp.send_keys(value)
                except Exception:
                    pass
                break


def apply_to_job(driver: webdriver.Firefox, url: str, whatsapp_target: Optional[str]):
    driver.get(url)
    WebDriverWait(driver, 20).until(lambda d: d.execute_script("return document.readyState") == "complete")
    time.sleep(0.8 + random.random() * 0.8)

    text = extract_text(driver)
    if detect_captcha(text):
        if whatsapp_target:
            send_whatsapp(whatsapp_target, f"⚠️ CAPTCHA/manual check needed on {url}. Please solve and confirm.")
        print("CAPTCHA/manual intervention required.")
        return

    apply_xpaths = [
        "//button[contains(translate(., 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'),'apply')]",
        "//a[contains(translate(., 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'),'apply')]",
        "//button[contains(translate(., 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'),'submit')]",
    ]

    clicked = False
    for xpath in apply_xpaths:
        try:
            btn = WebDriverWait(driver, 5).until(lambda d: d.find_element(By.XPATH, xpath))
            btn.click()
            clicked = True
            break
        except TimeoutException:
            continue

    if not clicked:
        print("Could not find apply button, opened page for manual apply.")
        return

    time.sleep(0.7 + random.random())
    fill_generic_fields(driver)
    print(f"Opened apply flow for: {url}")


def extract_apply_link(driver: webdriver.Firefox, fallback_url: str) -> str:
    candidates = []
    selectors = [
        "a[href*='apply']",
        "a[href*='jobs']",
        "a[href*='careers']",
        "a[href*='lever.co']",
        "a[href*='greenhouse.io']",
        "a[href*='workdayjobs']",
        "a[href*='ashbyhq.com']",
        "a[href*='smartrecruiters.com']",
    ]
    for selector in selectors:
        for anchor in driver.find_elements(By.CSS_SELECTOR, selector):
            href = (anchor.get_attribute("href") or "").strip()
            if not href:
                continue
            text = (anchor.text or "").lower()
            rank = 0
            if "apply" in text:
                rank += 3
            if looks_like_job_url(href):
                rank += 3
            if is_target_url(href):
                rank += 2
            if href.startswith("http"):
                rank += 1
            candidates.append((rank, href))
    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]
    return fallback_url


def has_meaningful_description(text: str) -> bool:
    normalized = re.sub(r"\s+", " ", text).strip()
    if len(normalized) < 250:
        return False
    words = re.findall(r"[A-Za-z0-9+#._-]+", normalized)
    return len(words) >= 45


def parse_job_age_months(text: str) -> Optional[float]:
    low = text.lower()

    match = re.search(r"found\s+(\d+)\s*(h|hr|hrs|hour|hours|d|day|days|w|week|weeks|mo|month|months)\s+ago", low)
    if not match:
        match = re.search(r"(\d+)\s*(h|hr|hrs|hour|hours|d|day|days|w|week|weeks|mo|month|months)\s+ago", low)
    if not match:
        return None

    value = float(match.group(1))
    unit = match.group(2)
    if unit in {"h", "hr", "hrs", "hour", "hours"}:
        return value / (24.0 * 30.0)
    if unit in {"d", "day", "days"}:
        return value / 30.0
    if unit in {"w", "week", "weeks"}:
        return value * 7.0 / 30.0
    return value


def location_allowed(title: str, text: str, url: str, preferred_locations: list[str]) -> bool:
    if not preferred_locations:
        return True
    blob = f"{title} {text[:4000]} {url}".lower()
    preferred = [location.lower() for location in preferred_locations]

    if any(location in blob for location in preferred):
        return True

    parsed = urlparse(url)
    path = parsed.path.lower()
    if "/location/" in path:
        slug = path.split("/location/", 1)[1].split("/", 1)[0].replace("-", " ")
        return any(location in slug for location in preferred)

    title_low = title.lower()
    match = re.search(r"jobs?\s+in\s+([a-z0-9 ,\-/]+)", title_low)
    if match:
        loc_blob = match.group(1)
        return any(location in loc_blob for location in preferred)

    return False


def load_seen(path: Path) -> set[str]:
    if not path.exists():
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return set(data.get("seen", []))
    except Exception:
        return set()


def save_seen(path: Path, seen: set[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"seen": sorted(seen)}, indent=2), encoding="utf-8")


def load_queue(path: Path) -> list[str]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        queue = data.get("queue", [])
        if isinstance(queue, list):
            return [item for item in queue if isinstance(item, str)]
        return []
    except Exception:
        return []


def save_queue(path: Path, queue: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"queue": queue}, indent=2), encoding="utf-8")


def append_jobs_csv(path: Path, jobs: list[Job]):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if not exists:
            writer.writerow(["company_name", "description", "apply_link"])
        for job in jobs:
            writer.writerow([job.company, re.sub(r"\s+", " ", job.description)[:1200], job.apply_link])


def load_index(path: Path) -> dict:
    if not path.exists():
        return {"next_id": 1, "items": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if "next_id" not in data or "items" not in data:
            return {"next_id": 1, "items": {}}
        return data
    except Exception:
        return {"next_id": 1, "items": {}}


def save_index(path: Path, index_data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index_data, indent=2), encoding="utf-8")


def assign_job_id(index_data: dict, job_url: str, payload: dict) -> int:
    for key, value in index_data["items"].items():
        if value.get("url") == job_url:
            index_data["items"][key].update(payload)
            return int(key)

    job_id = int(index_data["next_id"])
    index_data["items"][str(job_id)] = payload
    index_data["next_id"] = job_id + 1
    return job_id


def parse_profile_dir() -> str:
    ini = Path.home() / ".mozilla/firefox/profiles.ini"
    if not ini.exists():
        raise SystemExit("Firefox profiles.ini not found. Pass --profile-dir explicitly.")

    text = ini.read_text(encoding="utf-8", errors="ignore")
    paths = re.findall(r"^Path=(.+)$", text, flags=re.MULTILINE)
    if not paths:
        raise SystemExit("No Firefox profile found. Pass --profile-dir explicitly.")
    return str((Path.home() / ".mozilla/firefox" / paths[0]).resolve())


def main():
    load_dotenv_file(Path(".env"))

    parser = argparse.ArgumentParser(description="Multi-site job scanner + scorer + WhatsApp notifier")
    parser.add_argument("--name", default="default", help="Run name used for output folder when --csv-file is not set")
    parser.add_argument("--browser", choices=["chrome", "firefox"], default="chrome")
    parser.add_argument("--profile-dir", default=None)
    parser.add_argument("--threshold", type=float, default=4)
    parser.add_argument("--whatsapp-target", default=os.getenv("WHATSAPP_TARGET"))
    parser.add_argument(
        "--message-channel",
        default=os.getenv("OPENCLAW_MESSAGE_CHANNEL", "telegram"),
        help="Channel for OpenClaw message send (whatsapp/telegram/discord/etc) or whatsapp-web",
    )
    parser.add_argument("--message-target", default=os.getenv("OPENCLAW_MESSAGE_TARGET"), help="Target for selected --message-channel")
    parser.add_argument("--whatsapp-chat-name", default=os.getenv("OPENCLAW_WHATSAPP_CHAT_NAME"), help="Chat title for WhatsApp Web fallback mode")
    parser.add_argument(
        "--openclaw-command",
        default=os.getenv("OPENCLAW_COMMAND"),
        help="Full command prefix, e.g. 'docker exec openclaw_secure_agent node /app/openclaw.mjs'",
    )
    parser.add_argument("--openclaw-container", default=os.getenv("OPENCLAW_CONTAINER"), help="Container name for OpenClaw command routing")
    parser.add_argument("--max-pages", type=int, default=500)
    parser.add_argument("--max-job-links", type=int, default=10000)
    parser.add_argument("--max-age-months", type=float, default=3.0, help="Ignore jobs older than this many months when age can be detected")
    parser.add_argument("--use-brave-profile", action="store_true", default=env_flag("OPENCLAW_USE_BRAVE_PROFILE", False), help="Use Brave user-data-dir/profile for Chrome session")
    parser.add_argument("--page-timeout", type=int, default=12)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--apply-link")
    parser.add_argument("--apply-id", type=int)
    parser.add_argument("--state-file", default="openclaw_workspace/multi_jobs_seen.json")
    parser.add_argument("--index-file", default="openclaw_workspace/job_index.json")
    parser.add_argument("--queue-file", default="openclaw_workspace/multi_jobs_queue.json")
    parser.add_argument("--csv-file", default=None, help="Optional explicit CSV path. If omitted, uses out/<name>/sent_jobs.csv")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--google-search", action="store_true", help="Enable additional web discovery using DuckDuckGo queries")
    parser.add_argument("--max-alerts", type=int, default=1, help="Upper bound on WhatsApp alerts per run")
    parser.add_argument("--send-interval", type=float, default=5.0, help="Seconds between alerts")
    parser.add_argument("--llm-enrich", dest="llm_enrich", action="store_true", default=True, help="Use Gemini via OpenClaw to enrich WhatsApp job notes")
    parser.add_argument("--no-llm-enrich", dest="llm_enrich", action="store_false", help="Disable LLM enrichment")
    parser.add_argument("--print-each-scan", action="store_true", default=False, help="Print details for each scanned page")
    parser.add_argument("--brave-profile-dir", default="~/.config/BraveSoftware/Brave-Browser/Profile 5")
    parser.add_argument("--no-brave-profile", action="store_true", help="Disable loading historical URLs from Brave profile")
    args = parser.parse_args()

    profile_dir: Optional[Path] = None
    if args.profile_dir:
        profile_dir = Path(args.profile_dir).expanduser()
        if not profile_dir.exists():
            raise SystemExit(f"Firefox profile not found: {profile_dir}")
    else:
        try:
            profile = parse_profile_dir()
            profile_dir = Path(profile).expanduser()
            if not profile_dir.exists():
                profile_dir = None
        except SystemExit:
            profile_dir = None

    if profile_dir is None:
        print("WARN: No Firefox profile found, continuing with default temporary browser profile.")

    state_path = Path(args.state_file)
    seen = load_seen(state_path)
    queue_path = Path(args.queue_file)
    queue_urls = load_queue(queue_path)
    safe_name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", (args.name or "default")).strip("._") or "default"
    csv_path = Path(args.csv_file) if args.csv_file else Path("out") / safe_name / "sent_jobs.csv"

    index_path = Path(args.index_file)
    index_data = load_index(index_path)
    gemini_model = choose_gemini_model(args) if args.llm_enrich else None

    effective_channel = (args.message_channel or "whatsapp").strip().lower()
    if effective_channel == "telegram":
        effective_target = args.message_target or os.getenv("TELEGRAM_TARGET", "").strip() or None
    elif effective_channel == "whatsapp":
        effective_target = args.message_target or args.whatsapp_target
    else:
        effective_target = args.message_target or args.whatsapp_target

    if effective_channel == "telegram" and effective_target and ":" in effective_target:
        print("WARN: TELEGRAM target looks like a bot token, not a chat target. Use @username or numeric chat ID.")
        fixed = effective_target.split(":", 1)[0].strip()
        if fixed.startswith("@") and fixed[1:].isdigit():
            fixed = fixed[1:]
        if fixed and fixed != "@":
            print(f"WARN: Auto-correcting TELEGRAM target to '{fixed}'.")
            effective_target = fixed

    if effective_channel == "whatsapp-web" and args.headless:
        print("WARN: whatsapp-web mode requires visible browser; disabling headless automatically.")
        args.headless = False

    if effective_channel == "telegram":
        ensure_telegram_channel(args)

    preferred_locations = [
        os.getenv("LOCATION_PREF_1", "Bangalore").strip(),
        os.getenv("LOCATION_PREF_2", "Remote").strip(),
        os.getenv("LOCATION_PREF_3", "Hyderabad").strip(),
    ]
    preferred_locations = [item for item in preferred_locations if item]

    driver = create_driver(profile_dir, args.headless, args.page_timeout, args.browser, args.use_brave_profile)
    try:
        if args.browser == "chrome" and args.use_brave_profile:
            brave_user_data = Path(os.getenv("BRAVE_USER_DATA_DIR", "~/.config/BraveSoftware/Brave-Browser")).expanduser()
            brave_profile_name = os.getenv("BRAVE_PROFILE_DIR", "Profile 5")
            print(f"Using Brave binary/profile: user-data-dir={brave_user_data}, profile={brave_profile_name}")

        brave_urls = []
        if not args.no_brave_profile:
            brave_profile = Path(args.brave_profile_dir).expanduser()
            if brave_profile.exists():
                brave_urls = load_urls_from_brave_profile(brave_profile)

        if args.apply_id is not None:
            record = index_data["items"].get(str(args.apply_id))
            if not record:
                raise SystemExit(f"apply-id {args.apply_id} not found in index file")
            apply_to_job(driver, record.get("apply_link") or record["url"], args.whatsapp_target)
            return

        if args.apply_link:
            apply_to_job(driver, args.apply_link, args.whatsapp_target)
            return

        session_urls = load_urls_from_firefox_session(profile_dir) if profile_dir is not None else []
        seed_urls = list(dict.fromkeys(brave_urls + session_urls + SEED_URLS))

        if args.google_search:
            discovered = discover_with_search()
            seed_urls = list(dict.fromkeys(seed_urls + discovered))

        candidate_urls = collect_candidate_urls(driver, seed_urls, args.max_pages, args.max_job_links)

        if args.debug:
            per_site = {}
            for url in candidate_urls:
                host = urlparse(url).netloc.replace("www.", "")
                per_site[host] = per_site.get(host, 0) + 1
            print("Candidate URLs by site:")
            for host, count in sorted(per_site.items(), key=lambda x: x[1], reverse=True):
                print(f"  {host}: {count}")

        jobs = []
        scanned_pages = []
        for idx, url in enumerate(candidate_urls, start=1):
            try:
                driver.get(url)
                WebDriverWait(driver, 16).until(lambda d: d.execute_script("return document.readyState") == "complete")
                text = extract_text(driver)
                if detect_captcha(text):
                    if effective_target and effective_channel != "whatsapp-web":
                        send_openclaw_message(args, effective_channel, effective_target, f"⚠️ CAPTCHA/manual check needed while scanning: {url}")
                    continue

                title = get_title(driver)
                company = get_company(url, text)
                salary = get_salary(text)
                apply_link = extract_apply_link(driver, url)

                if not has_meaningful_description(text):
                    if args.debug:
                        print(f"Skipping weak JD content: {url}")
                    continue

                job_age_months = parse_job_age_months(text)
                if job_age_months is not None and job_age_months > args.max_age_months:
                    if args.debug:
                        print(f"Skipping old posting ({round(job_age_months,2)} months): {url}")
                    continue

                if not location_allowed(title, text, url, preferred_locations):
                    if args.debug:
                        print(f"Skipping location mismatch: {url}")
                    continue

                score, decision, proceed_points, caution_points, abort_points, top_hits = score_text(text)

                scanned_pages.append(
                    {
                        "url": url,
                        "title": title,
                        "company": company,
                        "score": score,
                        "decision": decision,
                        "snippet": re.sub(r"\s+", " ", text)[:260],
                    }
                )

                if args.print_each_scan:
                    scan_snippet = re.sub(r"\s+", " ", text)[:220]
                    print(
                        f"SCAN[{idx}/{len(candidate_urls)}] score={round(score,2)} decision={decision} "
                        f"company={company} title={title}\n  url={url}\n  snippet={scan_snippet}"
                    )

                if score >= args.threshold:
                    payload = {
                        "url": url,
                        "apply_link": apply_link,
                        "title": title,
                        "company": company,
                        "salary": salary,
                        "score": score,
                        "decision": decision,
                    }
                    job_id = assign_job_id(index_data, url, payload)
                    jobs.append(
                        Job(
                            job_id=job_id,
                            url=url,
                            title=title,
                            company=company,
                            apply_link=apply_link,
                            salary=salary,
                            description=text,
                            score=score,
                            proceed_points=proceed_points,
                            caution_points=caution_points,
                            abort_points=abort_points,
                            decision=decision,
                            top_hits=top_hits,
                        )
                    )

                if args.debug and idx % 100 == 0:
                    print(f"Scanned {idx}/{len(candidate_urls)} urls...")

            except Exception:
                continue

        jobs.sort(key=lambda item: item.score, reverse=True)
        print(f"Candidate job URLs: {len(candidate_urls)}")
        print(f"Jobs above threshold {args.threshold}: {len(jobs)}")

        jobs_by_url = {job.url: job for job in jobs}
        for job in jobs:
            if job.url not in seen and job.url not in queue_urls:
                queue_urls.append(job.url)

        if effective_target or effective_channel == "whatsapp-web":
            if queue_urls:
                sent = 0
                sent_jobs = []
                while queue_urls and sent < args.max_alerts:
                    next_url = queue_urls[0]
                    job = jobs_by_url.get(next_url)
                    if not job:
                        queue_urls.pop(0)
                        continue
                    message = format_message(job)
                    if args.llm_enrich:
                        enrich = llm_enrich_message(job, gemini_model, args)
                        message = f"{message}\n\nGemini analysis:\n{enrich[:1400]}"

                    if effective_channel == "whatsapp-web":
                        if not args.whatsapp_chat_name:
                            print("WARN: --whatsapp-chat-name is required for --message-channel whatsapp-web")
                            sent_ok = False
                        else:
                            sent_ok = send_whatsapp_web(driver, args.whatsapp_chat_name, message)
                    else:
                        if not effective_target:
                            print("WARN: --message-target (or --whatsapp-target) is required for channel sends")
                            sent_ok = False
                        else:
                            sent_ok = send_openclaw_message(args, effective_channel, effective_target, message)

                    if not sent_ok:
                        break
                    seen.add(job.url)
                    sent_jobs.append(job)
                    queue_urls.pop(0)
                    sent += 1

                    if sent < args.max_alerts and queue_urls:
                        time.sleep(max(0.0, args.send_interval))

                if sent_jobs:
                    append_jobs_csv(csv_path, sent_jobs)

                if effective_channel != "whatsapp-web" and effective_target:
                    _ = send_openclaw_message(
                        args,
                        effective_channel,
                        effective_target,
                        f"Scan done. Sent {sent} new job alerts above score {args.threshold}. Pending queue: {len(queue_urls)}. Reply: apply <id>",
                    )
            else:
                scanned_pages.sort(key=lambda x: x["score"], reverse=True)
                top_block = "\n".join(
                    [
                        f"#{i+1} score={round(item['score'],2)} | {item['company']} | {item['title']} | {item['url']}"
                        for i, item in enumerate(scanned_pages[:12])
                    ]
                )
                if effective_channel != "whatsapp-web" and effective_target:
                    _ = send_openclaw_message(
                        args,
                        effective_channel,
                        effective_target,
                        f"Scan complete: {len(candidate_urls)} pages checked, no new jobs above score {args.threshold}. Top scanned pages:\n{top_block}",
                    )

        save_seen(state_path, seen)
        save_index(index_path, index_data)
        save_queue(queue_path, queue_urls)

        for job in jobs[:30]:
            print(f"- #{job.job_id} | {round(job.score,2)} | {job.company} | {job.title} | {job.url}")

    finally:
        driver.quit()


if __name__ == "__main__":
    main()
