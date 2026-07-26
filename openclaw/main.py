from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import socket
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote_plus
from urllib.request import Request, urlopen
from xml.etree import ElementTree

from google import genai
from google.genai import types
from telegram import Update
from telegram.constants import ChatType
from telegram.ext import Application, ApplicationBuilder, CommandHandler, ContextTypes, MessageHandler, filters

from twikit_compat import patch_twikit_transaction

LOGGER = logging.getLogger("openclaw_lite")

DEFAULT_TOPICS = (
	"machine learning",
	"artificial intelligence",
	"robotics",
	"llms",
)

GOOGLE_NEWS_QUERY = quote_plus(
	'"Andrew Karpathy" OR "machine learning" OR "artificial intelligence" OR robotics'
)

DEFAULT_RSS_URLS = (
	f"https://news.google.com/rss/search?q={GOOGLE_NEWS_QUERY}&hl=en-US&gl=US&ceid=US:en",
	"https://openai.com/news/rss.xml",
	"https://blog.google/technology/ai/rss/",
	"https://huggingface.co/blog/feed.xml",
)

DEFAULT_HASHTAGS = ("#AI", "#MachineLearning", "#Robotics")

CURATED_HASHTAGS = (
	"#AI",
	"#MachineLearning",
	"#Robotics",
	"#LLM",
	"#AIAgents",
	"#GenerativeAI",
	"#DeepLearning",
	"#MLOps",
	"#NeuralNetworks",
	"#ComputerVision",
	"#NLP",
	"#DataScience",
	"#TechNews",
	"#OpenSource",
	"#GPT",
	"#VAE",
	"#Transformers",
)

HASHTAG_HINTS = (
	("#AIAgents", ("agent", "agents", "agentic", "workspace agent", "workspace agents")),
	("#GenerativeAI", ("generative ai", "gen ai", "chatgpt", "gemini", "claude", "copilot")),
	("#LLM", ("llm", "llms", "language model", "language models", "prompt", "reasoning model")),
	("#MachineLearning", ("machine learning", "ml", "model training", "fine-tuning", "fine tuning")),
	("#DeepLearning", ("deep learning", "neural", "transformer", "diffusion")),
	("#MLOps", ("mlops", "inference", "deployment", "serving", "pipeline")),
	("#Robotics", ("robot", "robots", "robotic", "robotics", "autonomous system")),
	("#AI", ("ai", "artificial intelligence")),
	("#NeuralNetworks", ("neural network", "neural networks", "nn", "cnn", "rnn")),
	("#ComputerVision", ("computer vision", "cv", "image recognition", "object detection")),
	("#NLP", ("nlp", "natural language", "text generation", "sentiment")),
	("#DataScience", ("data science", "data analysis", "analytics", "dataset")),
	("#GPT", ("gpt", "gpt-4", "gpt-5", "chatgpt", "openai")),
	("#VAE", ("vae", "variational", "autoencoder", "latent space")),
	("#Transformers", ("transformer", "attention mechanism", "self-attention")),
)

HASHTAG_PATTERN = re.compile(r"(?<!\w)(#[A-Za-z][A-Za-z0-9_]*)")
THREAD_MARKER_PATTERN = re.compile(r"(?im)^\s*(?:post|tweet|thread)\s*(\d+)\s*[:.)-]\s*")
SENTENCE_BOUNDARY_PATTERN = re.compile(r"(?<=[.!?])\s+")
INLINE_THREAD_COUNTER_PATTERN = re.compile(r"(?<!\w)\d+\s*/\s*\d+(?!\w)")

TOPIC_REQUEST_PATTERN = re.compile(
	r"(?:make\s*post|post\s*about|write\s*about|post\s*on|create\s*post)\s+(.+)",
	re.IGNORECASE,
)

MAX_X_POST_LENGTH = 280
DEFAULT_THREAD_POST_COUNT = 4
THREAD_DRAFT_BODY_LIMIT = 245
MIN_THREAD_BODY_LENGTH = 75

IMAGE_CACHE_DIR = Path("state/images")
IMAGE_CACHE_TTL = 86400  # 24 hours

SENSITIVE_PATTERNS = (
	re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
	re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
	re.compile(r"\b(?:\+?\d[\d().\s-]{7,}\d)\b"),
	re.compile(r"https?://(?:127\.0\.0\.1|localhost|\d{1,3}(?:\.\d{1,3}){3})"),
)


def configure_logging() -> None:
	level_name = os.getenv("LOG_LEVEL", "INFO").upper()
	level = getattr(logging, level_name, logging.INFO)
	logging.basicConfig(
		level=level,
		format="%(asctime)s %(levelname)s %(name)s %(message)s",
	)


def normalize_space(text: str) -> str:
	return re.sub(r"\s+", " ", text or "").strip()


def env_bool(name: str, default: bool) -> bool:
	value = os.getenv(name)
	if value is None:
		return default
	return value.strip().lower() in {"1", "true", "yes", "on"}


def env_csv(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
	value = os.getenv(name, "")
	items = tuple(part.strip() for part in value.split(",") if part.strip())
	return items or default


def parse_optional_int(value: str | None) -> int | None:
	if not value:
		return None
	value = value.strip()
	if value.startswith("-"):
		digits = value[1:]
	else:
		digits = value
	if not digits.isdigit():
		return None
	return int(value)


def utc_now_iso() -> str:
	return datetime.now(timezone.utc).isoformat(timespec="seconds")


def compact_headline(title: str) -> str:
	cleaned = normalize_space(title)
	cleaned = re.sub(r"\s+-\s+[^-]+$", "", cleaned)
	cleaned = re.sub(r"\s+\|\s+[^|]+$", "", cleaned)
	return cleaned.strip(' .-')


# ---------------------------------------------------------------------------
# Image support
# ---------------------------------------------------------------------------

def _image_cache_path(query: str) -> Path:
	IMAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
	query_hash = hashlib.sha256(query.lower().strip().encode()).hexdigest()[:16]
	return IMAGE_CACHE_DIR / f"{query_hash}.jpg"


def _image_cache_valid(path: Path) -> bool:
	if not path.exists():
		return False
	age = time.time() - path.stat().st_mtime
	return age < IMAGE_CACHE_TTL


def _download_bytes(url: str, timeout: int = 15) -> bytes | None:
	headers = {
		"User-Agent": (
			"Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
			"AppleWebKit/537.36 (KHTML, like Gecko) "
			"Chrome/120.0.0.0 Safari/537.36"
		),
	}
	try:
		req = Request(url, headers=headers)
		with urlopen(req, timeout=timeout) as resp:
			data = resp.read()
		if len(data) > 1000:
			return data
	except Exception:
		LOGGER.debug("Image download failed for %s", url, exc_info=True)
	return None


def _fetch_google_cse(query: str, api_key: str, cx: str) -> bytes | None:
	search_url = (
		f"https://www.googleapis.com/customsearch/v1"
		f"?key={quote_plus(api_key)}&cx={quote_plus(cx)}"
		f"&q={quote_plus(query)}&searchType=image&num=3&imgSize=medium&safe=active"
	)
	try:
		req = Request(search_url, headers={"User-Agent": "openclaw-lite/1.0"})
		with urlopen(req, timeout=15) as resp:
			data = json.loads(resp.read())
		for item in data.get("items", []):
			image_url = item.get("link", "")
			if image_url:
				img = _download_bytes(image_url)
				if img:
					return img
	except Exception:
		LOGGER.debug("Google CSE image search failed", exc_info=True)
	return None


def _fetch_unsplash(query: str) -> bytes | None:
	url = f"https://source.unsplash.com/800x600/?{quote_plus(query)}"
	return _download_bytes(url, timeout=20)


def _fetch_google_images_scrape(query: str) -> bytes | None:
	search_url = (
		f"https://www.google.com/search?q={quote_plus(query + ' AI ML')}"
		f"&tbm=isch&tbs=isz:m"
	)
	headers = {
		"User-Agent": (
			"Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
			"AppleWebKit/537.36 (KHTML, like Gecko) "
			"Chrome/120.0.0.0 Safari/537.36"
		),
	}
	try:
		req = Request(search_url, headers=headers)
		with urlopen(req, timeout=15) as resp:
			html = resp.read().decode("utf-8", errors="replace")
		img_urls = re.findall(
			r'"(https?://[^"]+\.(?:jpg|jpeg|png)(?:\?[^"]*)?)"', html,
		)
		for img_url in img_urls[:5]:
			if "gstatic" in img_url or "google" in img_url:
				continue
			img = _download_bytes(img_url)
			if img:
				return img
	except Exception:
		LOGGER.debug("Google Images scrape failed", exc_info=True)
	return None


def fetch_image_for_topic(
	query: str,
	google_cse_key: str | None = None,
	google_cse_cx: str | None = None,
) -> bytes | None:
	cache_path = _image_cache_path(query)
	if _image_cache_valid(cache_path):
		try:
			return cache_path.read_bytes()
		except OSError:
			pass

	image_bytes: bytes | None = None

	# Strategy 1: Google Custom Search API
	if google_cse_key and google_cse_cx:
		image_bytes = _fetch_google_cse(query, google_cse_key, google_cse_cx)

	# Strategy 2: Unsplash source
	if image_bytes is None:
		image_bytes = _fetch_unsplash(query)

	# Strategy 3: Google Images scrape
	if image_bytes is None:
		image_bytes = _fetch_google_images_scrape(query)

	if image_bytes:
		try:
			cache_path.write_bytes(image_bytes)
		except OSError:
			LOGGER.debug("Could not cache image to %s", cache_path, exc_info=True)

	return image_bytes


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AppConfig:
	gemini_api_key: str
	telegram_bot_token: str
	state_file: Path
	gemini_model: str
	post_interval_hours: int
	allowed_chat_id: int | None
	allow_first_private_chat: bool
	telegram_review_required: bool
	twitter_mode: str
	twitter_auto_post: bool
	thread_post_count: int
	author_context: str | None
	twikit_username: str | None
	twikit_email: str | None
	twikit_password: str | None
	twikit_totp_secret: str | None
	twikit_cookies_path: Path
	rss_urls: tuple[str, ...]
	trend_topics: tuple[str, ...]
	google_cse_key: str | None
	google_cse_cx: str | None
	daily_report_hour: int
	daily_original_hour: int

	@classmethod
	def from_env(cls) -> "AppConfig":
		gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
		telegram_bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
		missing = []
		if not gemini_api_key:
			missing.append("GEMINI_API_KEY")
		if not telegram_bot_token:
			missing.append("TELEGRAM_BOT_TOKEN")
		if missing:
			raise RuntimeError(
				f"Missing required environment variables: {', '.join(missing)}"
			)

		state_dir = Path(os.getenv("STATE_DIR", "./state")).expanduser().resolve()
		state_dir.mkdir(parents=True, exist_ok=True)

		interval_raw = os.getenv("POST_INTERVAL_HOURS", "5").strip()
		interval_hours = int(interval_raw) if interval_raw.isdigit() else 5
		if interval_hours < 1:
			interval_hours = 1

		thread_count_raw = os.getenv(
			"THREAD_POST_COUNT", str(DEFAULT_THREAD_POST_COUNT),
		).strip()
		thread_post_count = (
			int(thread_count_raw) if thread_count_raw.isdigit()
			else DEFAULT_THREAD_POST_COUNT
		)
		thread_post_count = min(max(thread_post_count, 2), 6)

		twitter_mode = (
			os.getenv("TWITTER_MODE", "dry-run").strip().lower() or "dry-run"
		)

		report_hour_raw = os.getenv("DAILY_REPORT_HOUR", "9").strip()
		report_hour = int(report_hour_raw) if report_hour_raw.isdigit() else 9
		report_hour = min(max(report_hour, 0), 23)

		original_hour_raw = os.getenv("DAILY_ORIGINAL_HOUR", "18").strip()
		original_hour = (
			int(original_hour_raw) if original_hour_raw.isdigit() else 18
		)
		original_hour = min(max(original_hour, 0), 23)

		return cls(
			gemini_api_key=gemini_api_key,
			telegram_bot_token=telegram_bot_token,
			state_file=state_dir / "state.json",
			gemini_model=(
				os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite-preview").strip()
				or "gemini-3.1-flash-lite-preview"
			),
			post_interval_hours=interval_hours,
			allowed_chat_id=parse_optional_int(
				os.getenv("TELEGRAM_ALLOWED_CHAT_ID"),
			),
			allow_first_private_chat=env_bool("ALLOW_FIRST_PRIVATE_CHAT", True),
			telegram_review_required=env_bool("TELEGRAM_REVIEW_REQUIRED", True),
			twitter_mode=twitter_mode,
			twitter_auto_post=env_bool("TWITTER_AUTO_POST", False),
			thread_post_count=thread_post_count,
			author_context=os.getenv("AUTHOR_CONTEXT", "").strip() or None,
			twikit_username=os.getenv("TWIKIT_USERNAME", "").strip() or None,
			twikit_email=os.getenv("TWIKIT_EMAIL", "").strip() or None,
			twikit_password=os.getenv("TWIKIT_PASSWORD", "").strip() or None,
			twikit_totp_secret=(
				os.getenv("TWIKIT_TOTP_SECRET", "").strip() or None
			),
			twikit_cookies_path=Path(
				os.getenv(
					"TWIKIT_COOKIES_PATH",
					str(state_dir / "twikit-cookies.json"),
				),
			).expanduser().resolve(),
			rss_urls=env_csv("TREND_RSS_URLS", DEFAULT_RSS_URLS),
			trend_topics=env_csv("TREND_TOPICS", DEFAULT_TOPICS),
			google_cse_key=os.getenv("GOOGLE_CSE_KEY", "").strip() or None,
			google_cse_cx=os.getenv("GOOGLE_CSE_CX", "").strip() or None,
			daily_report_hour=report_hour,
			daily_original_hour=original_hour,
		)


# ---------------------------------------------------------------------------
# State store with conversation history and post history
# ---------------------------------------------------------------------------

class StateStore:
	def __init__(self, path: Path) -> None:
		self.path = path
		self.path.parent.mkdir(parents=True, exist_ok=True)
		self._lock = RLock()
		self._data: dict[str, Any] = {
			"allowed_chat_id": None,
			"last_draft": None,
			"last_headlines": [],
			"last_post_result": None,
			"updated_at": None,
			"conversation_history": [],
			"post_history": [],
			"pending_action": None,
		}
		self.load()

	def load(self) -> None:
		if not self.path.exists():
			self.save()
			return
		try:
			loaded = json.loads(self.path.read_text(encoding="utf-8"))
		except (OSError, json.JSONDecodeError):
			LOGGER.warning(
				"State file was unreadable, starting fresh", exc_info=True,
			)
			self.save()
			return
		if isinstance(loaded, dict):
			self._data.update(loaded)

	def save(self) -> None:
		with self._lock:
			self._data["updated_at"] = utc_now_iso()
			temp_path = self.path.with_suffix(".tmp")
			temp_path.write_text(
				json.dumps(self._data, indent=2), encoding="utf-8",
			)
			temp_path.replace(self.path)

	def get_allowed_chat_id(self, configured_chat_id: int | None) -> int | None:
		return (
			configured_chat_id
			if configured_chat_id is not None
			else self._data.get("allowed_chat_id")
		)

	def bind_first_chat(self, chat_id: int) -> None:
		with self._lock:
			if self._data.get("allowed_chat_id") is None:
				self._data["allowed_chat_id"] = chat_id
				self.save()

	def set_last_draft(
		self, draft_text: str, headlines: list[dict[str, str]],
	) -> None:
		with self._lock:
			self._data["last_draft"] = {
				"text": draft_text,
				"posts": [draft_text],
				"created_at": utc_now_iso(),
			}
			self._data["last_headlines"] = headlines
			self.save()

	def set_last_thread_draft(
		self, posts: list[str], headlines: list[dict[str, str]],
	) -> None:
		with self._lock:
			clean_posts = [
				normalize_space(post) for post in posts if normalize_space(post)
			]
			preview_text = "\n\n".join(clean_posts)
			self._data["last_draft"] = {
				"text": preview_text,
				"posts": clean_posts,
				"created_at": utc_now_iso(),
			}
			self._data["last_headlines"] = headlines
			self.save()

	def last_draft(self) -> dict[str, Any] | None:
		draft = self._data.get("last_draft")
		return draft if isinstance(draft, dict) else None

	def last_draft_posts(self) -> list[str]:
		draft = self.last_draft() or {}
		posts = draft.get("posts")
		if isinstance(posts, list):
			return [
				normalize_space(str(post))
				for post in posts
				if normalize_space(str(post))
			]
		text = draft.get("text")
		if isinstance(text, str) and normalize_space(text):
			return [normalize_space(text)]
		return []

	def last_headlines(self) -> list[dict[str, str]]:
		headlines = self._data.get("last_headlines")
		return headlines if isinstance(headlines, list) else []

	def set_last_post_result(self, result: dict[str, Any]) -> None:
		with self._lock:
			self._data["last_post_result"] = result
			self.save()

	def last_post_result(self) -> dict[str, Any] | None:
		result = self._data.get("last_post_result")
		return result if isinstance(result, dict) else None

	# -- Conversation history -------------------------------------------------

	def add_conversation(self, role: str, text: str) -> None:
		with self._lock:
			history = self._data.get("conversation_history")
			if not isinstance(history, list):
				history = []
				self._data["conversation_history"] = history
			history.append({
				"role": role,
				"text": text,
				"timestamp": utc_now_iso(),
			})
			self._data["conversation_history"] = history[-50:]
			self.save()

	def get_conversation_context(self, limit: int = 10) -> list[dict]:
		history = self._data.get("conversation_history")
		if not isinstance(history, list):
			return []
		return history[-limit:]

	# -- Post history ---------------------------------------------------------

	def add_post_history(self, posts: list[str], result: dict) -> None:
		with self._lock:
			ph = self._data.get("post_history")
			if not isinstance(ph, list):
				ph = []
				self._data["post_history"] = ph
			ph.append({
				"posts": posts,
				"result": result,
				"timestamp": utc_now_iso(),
			})
			self._data["post_history"] = ph[-100:]
			self.save()

	def get_post_history(self, limit: int = 5) -> list[dict]:
		ph = self._data.get("post_history")
		if not isinstance(ph, list):
			return []
		return ph[-limit:]

	# -- Pending action state -------------------------------------------------

	def set_pending_action(self, action: str | None) -> None:
		with self._lock:
			self._data["pending_action"] = action
			self.save()

	def pending_action(self) -> str | None:
		return self._data.get("pending_action")


# ---------------------------------------------------------------------------
# Gemini agent
# ---------------------------------------------------------------------------

class GeminiAgent:
	def __init__(
		self,
		api_key: str,
		model: str,
		author_context: str | None,
		thread_post_count: int,
	) -> None:
		self._client = genai.Client(api_key=api_key)
		self._model = model
		self._author_context = author_context
		self._thread_post_count = thread_post_count

	def _build_thinking_config(self) -> types.ThinkingConfig | None:
		model_fields = getattr(types.ThinkingConfig, "model_fields", {})
		if "thinking_budget" in model_fields:
			return types.ThinkingConfig(thinking_budget=-1)
		if "thinking_level" in model_fields:
			thinking_level_value: Any = "high"
			thinking_level_enum = getattr(types, "ThinkingLevel", None)
			if thinking_level_enum is not None and hasattr(
				thinking_level_enum, "HIGH",
			):
				thinking_level_value = getattr(thinking_level_enum, "HIGH")
			return types.ThinkingConfig(thinking_level=thinking_level_value)
		return None

	def _extract_text(self, response: Any) -> str:
		text = getattr(response, "text", None)
		if isinstance(text, str) and text.strip():
			return text.strip()

		parts: list[str] = []
		for candidate in getattr(response, "candidates", []) or []:
			content = getattr(candidate, "content", None)
			if content is None:
				continue
			for part in getattr(content, "parts", []) or []:
				part_text = getattr(part, "text", None)
				if part_text:
					parts.append(str(part_text))
		return normalize_space("\n".join(parts))

	def _generate(self, prompt: str) -> str:
		thinking_config = self._build_thinking_config()
		config_kwargs: dict[str, Any] = {}
		if thinking_config is not None:
			config_kwargs["thinking_config"] = thinking_config
		config = types.GenerateContentConfig(**config_kwargs)
		response = self._client.models.generate_content(
			model=self._model,
			contents=prompt,
			config=config,
		)
		text = self._extract_text(response)
		if not text:
			raise RuntimeError("Gemini returned an empty response")
		return text

	def _build_context_block(self, context: list[dict] | None) -> str:
		if not context:
			return ""
		lines: list[str] = []
		for entry in context[-8:]:
			role = entry.get("role", "unknown")
			text = normalize_space(str(entry.get("text", "")))
			if text:
				lines.append(f"[{role}]: {text[:200]}")
		if not lines:
			return ""
		return "Recent conversation context:\n" + "\n".join(lines) + "\n\n"

	async def reply(
		self, user_text: str, context: list[dict] | None = None,
	) -> str:
		context_block = self._build_context_block(context)
		prompt = (
			"You are OpenClaw Lite running on a Raspberry Pi. "
			"Reply briefly, clearly, and practically. "
			"Do not mention secrets, credentials, or private information. "
			"Use at most 3 short sentences.\n\n"
			f"{context_block}"
			f"User message: {user_text}"
		)
		return await asyncio.to_thread(self._generate, prompt)

	async def draft_thread(
		self,
		headlines: list[dict[str, str]],
		topics: tuple[str, ...],
		context: list[dict] | None = None,
	) -> str:
		bulletin = "\n".join(
			f"- {item['title']} ({item['source']})"
			for item in headlines[:8]
		)
		author_line = (
			f"Author context: {self._author_context}.\n"
			if self._author_context else ""
		)
		context_block = self._build_context_block(context)
		prompt = (
			"You draft public X threads for a technically strong "
			"AI, ML, and robotics builder profile.\n"
			f"{author_line}"
			f"{context_block}"
			"Use only the provided headlines. Do not invent facts, "
			"performance claims, product details, or timelines. "
			"Do not include links, credentials, private details, "
			"investment advice, or internal information. "
			f"Write a detailed {self._thread_post_count}-post thread "
			"when enough material exists, otherwise write 3 posts. "
			"Each post should carry one clear idea, sound credible, "
			"and stay under 230 characters before numbering and "
			"final hashtags. "
			"Avoid bullet lists inside each post. "
			"Where relevant, include math notation using Unicode "
			"characters (\u2211, \u222b, \u2202, \u2207, \u03b8, "
			"\u03b1, \u03b2, \u03c3, \u03bc, \u03bb, \u03c0, "
			"\u03b5, \u2208, \u2248, \u2192, \u2200, \u2203, "
			"\u2264, \u2265) to add technical depth. "
			"Only the final post may naturally end with hashtags.\n"
			"Format exactly like this and do not add anything else:\n"
			"POST 1: ...\nPOST 2: ...\nPOST 3: ...\nPOST 4: ...\n\n"
			f"Priority topics: {', '.join(topics)}\n"
			f"Headlines:\n{bulletin}"
		)
		return await asyncio.to_thread(self._generate, prompt)

	async def generate_topic_post(
		self, topic: str, with_math: bool = True,
	) -> str:
		math_instruction = ""
		if with_math:
			math_instruction = (
				"Include relevant math notation using Unicode characters "
				"where appropriate. "
				"For example: loss functions like L = -\u2211 y\u1d62 "
				"log(\u0177\u1d62), gradients like \u2207\u03b8, "
				"distributions like p(z|x), integrals like "
				"\u222bp(x|z)p(z)dz, norms like \u2016x\u2016\u2082, "
				"and operators like softmax(x\u1d62) = "
				"e\u02e3\u2071 / \u2211\u2c7c e\u02e3\u02b2. "
				"Use Unicode subscripts/superscripts where possible "
				"(\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087"
				"\u2088\u2089, \u2070\u00b9\u00b2\u00b3\u2074\u2075"
				"\u2076\u2077\u2078\u2079). "
			)
		author_line = (
			f"Author context: {self._author_context}.\n"
			if self._author_context else ""
		)
		prompt = (
			"You draft public X threads for a technically strong "
			"AI, ML, and robotics builder profile.\n"
			f"{author_line}"
			f"Write a detailed, educational "
			f"{self._thread_post_count}-post thread about: {topic}\n"
			"Each post should carry one clear idea, sound credible, "
			"and stay under 230 characters before numbering and "
			"final hashtags. "
			"Be technically detailed and insightful. "
			"Avoid bullet lists inside each post. "
			f"{math_instruction}"
			"Only the final post may naturally end with hashtags.\n"
			"Format exactly like this and do not add anything else:\n"
			"POST 1: ...\nPOST 2: ...\nPOST 3: ...\nPOST 4: ...\n"
		)
		return await asyncio.to_thread(self._generate, prompt)

	async def suggest_image_query(self, post_text: str) -> str:
		prompt = (
			"Given this social media post about AI/ML, suggest a "
			"concise 2-4 word image search query that would find a "
			"relevant, visually appealing image. "
			"Return ONLY the search query, nothing else.\n\n"
			f"Post: {post_text[:500]}"
		)
		result = await asyncio.to_thread(self._generate, prompt)
		return normalize_space(result).strip("\"'").strip()[:60]

	async def pick_trending_topic(self) -> str:
		prompt = (
			"Pick one specific trending AI/ML/robotics topic that "
			"would make a great educational X thread today. "
			"Choose from areas like: transformer architectures, "
			"reinforcement learning, diffusion models, "
			"variational autoencoders, graph neural networks, "
			"federated learning, model compression, "
			"RLHF, mixture of experts, state space models, "
			"vision transformers, multimodal AI, "
			"autonomous robotics, neural architecture search, "
			"or any other cutting-edge topic. "
			"Return ONLY the topic name in 2-5 words, nothing else."
		)
		result = await asyncio.to_thread(self._generate, prompt)
		return normalize_space(result).strip("\"'").strip()[:80]


# ---------------------------------------------------------------------------
# RSS headlines
# ---------------------------------------------------------------------------

def fetch_headlines(
	rss_urls: tuple[str, ...], total_limit: int = 8,
) -> list[dict[str, str]]:
	headers = {"User-Agent": "openclaw-lite/1.0"}
	seen: set[str] = set()
	headlines: list[dict[str, str]] = []

	for rss_url in rss_urls:
		if len(headlines) >= total_limit:
			break
		try:
			request = Request(rss_url, headers=headers)
			with urlopen(request, timeout=20) as response:
				payload = response.read()
		except (
			HTTPError, URLError, TimeoutError, socket.timeout,
			ConnectionError, ConnectionResetError, OSError,
		):
			LOGGER.warning(
				"Could not fetch RSS feed %s", rss_url, exc_info=True,
			)
			continue

		try:
			root = ElementTree.fromstring(payload)
		except ElementTree.ParseError:
			LOGGER.warning(
				"Could not parse RSS feed %s", rss_url, exc_info=True,
			)
			continue

		feed_source = root.findtext("./channel/title") or rss_url
		feed_count = 0
		for item in root.findall("./channel/item"):
			title = compact_headline(item.findtext("title", ""))
			if not title:
				continue
			key = title.casefold()
			if key in seen:
				continue
			link = normalize_space(item.findtext("link", ""))
			source = (
				normalize_space(item.findtext("source", ""))
				or normalize_space(feed_source)
			)
			headlines.append({
				"title": title, "link": link, "source": source,
			})
			seen.add(key)
			feed_count += 1
			if feed_count >= 3 or len(headlines) >= total_limit:
				break

	return headlines[:total_limit]


# ---------------------------------------------------------------------------
# Thread text processing
# ---------------------------------------------------------------------------

def trim_text(text: str, limit: int = MAX_X_POST_LENGTH) -> str:
	cleaned = normalize_space(text)
	if len(cleaned) <= limit:
		return cleaned
	trimmed = cleaned[: max(limit - 3, 0)].rstrip()
	if " " in trimmed:
		trimmed = trimmed.rsplit(" ", 1)[0]
	trimmed = trimmed.rstrip(" .")
	if not trimmed:
		return cleaned[:limit].rstrip()
	return f"{trimmed}..."


def sanitize_public_text(text: str) -> str:
	cleaned = normalize_space(text)
	cleaned = re.sub(r"https?://\S+", "", cleaned)
	cleaned = cleaned.replace("\u200b", "")
	cleaned = THREAD_MARKER_PATTERN.sub("", cleaned)
	cleaned = INLINE_THREAD_COUNTER_PATTERN.sub("", cleaned)
	cleaned = normalize_space(cleaned)
	cleaned = cleaned.strip(" -")
	for pattern in SENSITIVE_PATTERNS:
		if pattern.search(cleaned):
			raise ValueError("Tweet draft contains sensitive content")
	return cleaned


def describe_post_error(exc: Exception) -> dict[str, str]:
	error = normalize_space(str(exc)) or exc.__class__.__name__
	details = {
		"status": "failed",
		"error": error,
	}
	raw_error = exc.args[0] if exc.args else None
	if not isinstance(raw_error, dict):
		return details

	code = raw_error.get("code")
	if code is None:
		extensions = raw_error.get("extensions")
		if isinstance(extensions, dict):
			code = extensions.get("code")
	message = (
		normalize_space(str(raw_error.get("message", error))) or error
	)
	details["error"] = message

	if code == 226:
		details["status"] = "blocked"
		details["recovery_hint"] = (
			"X flagged this action as automated. Wait a bit before "
			"retrying. If it keeps happening later, refresh the saved "
			"browser-derived cookie session on the Pi."
		)

	return details


def split_long_post(text: str, limit: int) -> list[str]:
	words = normalize_space(text).split()
	if not words:
		return []
	chunks: list[str] = []
	current: list[str] = []
	for word in words:
		candidate = " ".join([*current, word])
		if current and len(candidate) > limit:
			chunks.append(" ".join(current))
			current = [word]
		else:
			current.append(word)
	if current:
		chunks.append(" ".join(current))
	return [trim_text(chunk, limit) for chunk in chunks if chunk]


def expand_thread_section(text: str, limit: int) -> list[str]:
	sanitized = sanitize_public_text(text)
	if not sanitized:
		return []
	if len(sanitized) <= limit:
		return [sanitized]

	sentences = [
		segment
		for segment in SENTENCE_BOUNDARY_PATTERN.split(sanitized)
		if segment
	]
	if not sentences:
		return split_long_post(sanitized, limit)

	chunks: list[str] = []
	current = ""
	for sentence in sentences:
		candidate = sentence if not current else f"{current} {sentence}"
		if current and len(candidate) > limit:
			chunks.append(current)
			current = sentence
		elif len(candidate) > limit:
			chunks.extend(split_long_post(sentence, limit))
			current = ""
		else:
			current = candidate
	if current:
		chunks.append(current)
	return [trim_text(chunk, limit) for chunk in chunks if chunk]


def parse_thread_posts(text: str, limit: int) -> list[str]:
	raw_text = text.replace("\r\n", "\n").strip()
	if not raw_text:
		return []

	matches = list(THREAD_MARKER_PATTERN.finditer(raw_text))
	sections: list[str] = []
	if matches:
		for index, match in enumerate(matches):
			start = match.end()
			end = (
				matches[index + 1].start()
				if index + 1 < len(matches)
				else len(raw_text)
			)
			sections.append(raw_text[start:end].strip())
	else:
		sections = [
			block.strip()
			for block in re.split(r"\n\s*\n", raw_text)
			if block.strip()
		]

	posts: list[str] = []
	for section in sections:
		posts.extend(expand_thread_section(section, limit))
	return rebalance_thread_posts(
		[post for post in posts if post], limit=limit,
	)


def build_thread_preview(posts: list[str]) -> str:
	return "\n\n".join(
		f"[{index}/{len(posts)}] {post}"
		for index, post in enumerate(posts, start=1)
	)


def rebalance_thread_posts(
	posts: list[str], limit: int = THREAD_DRAFT_BODY_LIMIT,
) -> list[str]:
	balanced = [
		normalize_space(post) for post in posts if normalize_space(post)
	]
	index = 0
	while index < len(balanced):
		current = balanced[index]
		if len(current) >= MIN_THREAD_BODY_LENGTH or len(balanced) <= 1:
			index += 1
			continue

		if index + 1 < len(balanced):
			candidate = normalize_space(
				f"{current} {balanced[index + 1]}",
			)
			if len(candidate) <= limit:
				balanced[index + 1] = candidate
				balanced.pop(index)
				continue

		if index > 0:
			candidate = normalize_space(
				f"{balanced[index - 1]} {current}",
			)
			if len(candidate) <= limit:
				balanced[index - 1] = candidate
				balanced.pop(index)
				continue

		index += 1

	return balanced


def fallback_thread(
	headlines: list[dict[str, str]],
	topics: tuple[str, ...],
	post_count: int,
) -> list[str]:
	if not headlines:
		base_posts = [
			"AI, ML, and robotics builders are winning by shipping "
			"practical systems instead of louder demos. Smaller useful "
			"models, clean evaluation loops, and faster deployment are "
			"the real edge right now.",
			"The pattern across public releases is consistent: teams "
			"are tightening inference costs, improving agent reliability, "
			"and making model behavior easier to measure in production.",
			"The best near-term opportunity is still boring execution "
			"done well: strong data pipelines, focused product bets, "
			"and repeatable delivery around real user workflows.",
		]
		return finalize_thread_posts(
			base_posts[: max(2, min(post_count, len(base_posts)))],
			topics=topics,
			headlines=headlines,
		)

	titles = [
		compact_headline(item["title"])
		for item in headlines[: max(4, post_count * 2)]
	]
	base_posts = [
		f"AI, ML, and robotics watch: {titles[0]}"
		+ (f". {titles[1]}" if len(titles) > 1 else "")
		+ ". The common thread is steady movement toward deployable "
		"systems and clearer product value.",
	]
	for start in range(2, len(titles), 2):
		pair = titles[start:start + 2]
		if not pair:
			continue
		joined = "; ".join(pair)
		base_posts.append(
			f"Another signal from the latest public updates: {joined}. "
			"The practical takeaway is that tooling, model efficiency, "
			"and execution discipline still matter more than noise.",
		)
	base_posts.append(
		"The build lesson is simple: stay close to useful workflows, "
		"keep evaluation honest, and turn public AI progress into "
		"reliable systems people will actually use.",
	)
	return finalize_thread_posts(
		base_posts[:post_count], topics=topics, headlines=headlines,
	)


# ---------------------------------------------------------------------------
# Hashtags
# ---------------------------------------------------------------------------

def finalize_thread_posts(
	posts: list[str],
	topics: tuple[str, ...] = (),
	headlines: list[dict[str, str]] | None = None,
) -> list[str]:
	clean_posts: list[str] = []
	for post in posts:
		cleaned = sanitize_public_text(post)
		if cleaned:
			clean_posts.append(cleaned)
	if not clean_posts:
		raise ValueError("Thread draft was empty after sanitization")

	hashtag_pool = list(
		infer_hashtags(
			" ".join(clean_posts), topics=topics, headlines=headlines,
		),
	)
	if len(hashtag_pool) < 2:
		for hashtag in DEFAULT_HASHTAGS:
			if hashtag not in hashtag_pool:
				hashtag_pool.append(hashtag)
			if len(hashtag_pool) >= 2:
				break

	total = len(clean_posts)
	final_posts: list[str] = []
	for index, post in enumerate(clean_posts, start=1):
		body = normalize_space(HASHTAG_PATTERN.sub("", post))
		prefixed = f"{index}/{total} {body}".strip()
		if index == total:
			final_posts.append(apply_hashtags(prefixed, hashtag_pool))
		else:
			final_posts.append(trim_text(prefixed, MAX_X_POST_LENGTH))
	return final_posts


def extract_hashtags(text: str) -> list[str]:
	hashtags: list[str] = []
	seen: set[str] = set()
	for hashtag in HASHTAG_PATTERN.findall(text or ""):
		key = hashtag.casefold()
		if key in seen:
			continue
		seen.add(key)
		hashtags.append(hashtag)
	return hashtags


def infer_hashtags(
	text: str,
	topics: tuple[str, ...] = (),
	headlines: list[dict[str, str]] | None = None,
	limit: int = 4,
) -> tuple[str, ...]:
	context_parts = [normalize_space(text)]
	context_parts.extend(normalize_space(topic) for topic in topics)
	for item in headlines or []:
		context_parts.append(normalize_space(item.get("title", "")))
	context = " ".join(
		part for part in context_parts if part
	).casefold()

	selected: list[str] = []
	for hashtag, keywords in HASHTAG_HINTS:
		if any(keyword in context for keyword in keywords):
			selected.append(hashtag)

	for hashtag in DEFAULT_HASHTAGS:
		if hashtag not in selected:
			selected.append(hashtag)

	return tuple(selected[:limit])


def apply_hashtags(text: str, hashtags: list[str]) -> str:
	body = normalize_space(HASHTAG_PATTERN.sub("", text))
	clean_hashtags: list[str] = []
	seen: set[str] = set()
	for hashtag in hashtags:
		tag = hashtag if hashtag.startswith("#") else f"#{hashtag}"
		key = tag.casefold()
		if key in seen:
			continue
		seen.add(key)
		clean_hashtags.append(tag)

	suffix = " ".join(clean_hashtags[:4])
	if not suffix:
		return body
	if not body:
		return suffix[:280]

	available = 280 - len(suffix) - 1
	if available <= 0:
		return suffix[:280]

	if len(body) > available:
		trimmed = body[:max(available - 3, 0)].rstrip()
		if " " in trimmed:
			trimmed = trimmed.rsplit(" ", 1)[0]
		body = (
			(trimmed.rstrip(" .") + "...")
			if trimmed
			else body[:available].rstrip(" .")
		)

	return f"{body} {suffix}".strip()


# ---------------------------------------------------------------------------
# Posters
# ---------------------------------------------------------------------------

class DryRunPoster:
	async def post(
		self, posts: list[str], image_bytes: bytes | None = None,
	) -> dict[str, Any]:
		LOGGER.info("Dry-run thread prepared with %s posts", len(posts))
		if image_bytes:
			LOGGER.info(
				"Dry-run: image provided (%d bytes), "
				"would attach to first post",
				len(image_bytes),
			)
		return {
			"mode": "dry-run",
			"status": "prepared",
			"posted_at": utc_now_iso(),
			"text": "\n\n".join(posts),
			"posts": posts,
			"post_count": len(posts),
			"image_attached": image_bytes is not None,
		}


class TwikitPoster:
	def __init__(self, config: AppConfig) -> None:
		self._config = config

	async def _upload_image(
		self, client: Any, image_bytes: bytes,
	) -> str | None:
		try:
			media = await client.upload_media(
				image_bytes,
				wait_for_completion=True,
				media_type="image/jpeg",
				media_category="tweet_image",
			)
			media_id = getattr(media, "media_id", None) or (
				media if isinstance(media, str) else None
			)
			if media_id:
				return str(media_id)
			if isinstance(media, dict):
				return str(
					media.get("media_id")
					or media.get("media_id_string", ""),
				)
			return str(media) if media else None
		except Exception:
			LOGGER.warning("Image upload to X failed", exc_info=True)
			return None

	async def _create_post(
		self,
		client: Any,
		text: str,
		reply_to: str | None = None,
		media_ids: list[str] | None = None,
	) -> str:
		media_entities = media_ids if media_ids else []
		response, _ = await client.gql.create_tweet(
			False,
			text,
			media_entities,
			None,
			reply_to,
			None,
			None,
			False,
			None,
			None,
			None,
		)
		errors = response.get("errors")
		if errors:
			from twikit.errors import (
				CouldNotTweet,
				raise_exceptions_from_response,
			)

			raise_exceptions_from_response(errors)
			raise CouldNotTweet(
				errors[0] if errors else "Failed to post a tweet.",
			)

		tweet_data = (
			response.get("data", {})
			.get("create_tweet", {})
			.get("tweet_results", {})
		)
		tweet_result = (
			tweet_data.get("result", tweet_data)
			if isinstance(tweet_data, dict) else {}
		)
		tweet_id = tweet_result.get("rest_id") or tweet_result.get("id")
		if tweet_id is None:
			raise RuntimeError(
				"X returned no post id for the created tweet",
			)
		return str(tweet_id)

	async def _build_client(self) -> tuple[Any, str]:
		patch_twikit_transaction()
		try:
			from twikit import Client
		except ImportError as exc:
			raise RuntimeError("twikit is not installed") from exc

		client = Client("en-US")
		cookies_path = str(self._config.twikit_cookies_path)
		if self._config.twikit_cookies_path.exists():
			client.load_cookies(cookies_path)
			return client, "cookies"

		if (
			not self._config.twikit_username
			or not self._config.twikit_password
		):
			raise RuntimeError(
				"Twikit mode requires a saved cookies file "
				"or X account credentials",
			)

		client = Client("en-US")
		await client.login(
			auth_info_1=self._config.twikit_username,
			auth_info_2=(
				self._config.twikit_email or self._config.twikit_username
			),
			password=self._config.twikit_password,
			totp_secret=self._config.twikit_totp_secret,
			cookies_file=cookies_path,
		)
		return client, "login"

	async def post(
		self, posts: list[str], image_bytes: bytes | None = None,
	) -> dict[str, Any]:
		thread_posts = [
			normalize_space(post) for post in posts if normalize_space(post)
		]
		if not thread_posts:
			raise RuntimeError(
				"No thread posts were available to publish",
			)

		client, auth_source = await self._build_client()

		# Upload image if provided (for the first post only)
		first_post_media_ids: list[str] | None = None
		if image_bytes:
			media_id = await self._upload_image(client, image_bytes)
			if media_id:
				first_post_media_ids = [media_id]
				LOGGER.info(
					"Image uploaded to X, media_id=%s", media_id,
				)

		thread_ids: list[str] = []
		reply_to: str | None = None
		try:
			for idx, post in enumerate(thread_posts):
				use_media = first_post_media_ids if idx == 0 else None
				tweet_id = await self._create_post(
					client, post, reply_to=reply_to, media_ids=use_media,
				)
				thread_ids.append(tweet_id)
				reply_to = tweet_id
		except Exception:
			if thread_ids:
				for tweet_id in reversed(thread_ids):
					try:
						await client.gql.delete_tweet(tweet_id)
					except Exception:
						LOGGER.warning(
							"Could not delete partial thread post %s "
							"after publish failure",
							tweet_id,
							exc_info=True,
						)
			raise

		url = None
		try:
			settings, _ = await client.v11.settings()
			screen_name = (
				settings.get("screen_name")
				if isinstance(settings, dict) else None
			)
			if screen_name and thread_ids:
				url = (
					f"https://x.com/{screen_name}"
					f"/status/{thread_ids[0]}"
				)
		except Exception:
			LOGGER.debug(
				"Could not resolve X screen name after posting thread",
				exc_info=True,
			)

		return {
			"mode": "twikit",
			"status": "posted",
			"posted_at": utc_now_iso(),
			"auth_source": auth_source,
			"id": thread_ids[0] if thread_ids else "unknown",
			"thread_ids": thread_ids,
			"post_count": len(thread_posts),
			"url": url,
			"text": "\n\n".join(thread_posts),
			"posts": thread_posts,
			"image_attached": first_post_media_ids is not None,
		}


# ---------------------------------------------------------------------------
# Bot service
# ---------------------------------------------------------------------------

class BotService:
	def __init__(self, config: AppConfig, state: StateStore) -> None:
		self.config = config
		self.state = state
		self.gemini = GeminiAgent(
			config.gemini_api_key,
			config.gemini_model,
			config.author_context,
			config.thread_post_count,
		)

	def _build_poster(self) -> Any:
		if self.config.twitter_mode == "twikit":
			has_cookies = self.config.twikit_cookies_path.exists()
			has_creds = bool(
				self.config.twikit_username and self.config.twikit_password,
			)
			if has_cookies or has_creds:
				return TwikitPoster(self.config)
			LOGGER.warning(
				"TWITTER_MODE=twikit but no cookies or credentials "
				"are available yet; falling back to dry-run",
			)
		return DryRunPoster()

	def allowed_chat_id(self) -> int | None:
		return self.state.get_allowed_chat_id(self.config.allowed_chat_id)

	def x_auth_status(self) -> str:
		if self.config.twikit_cookies_path.exists():
			return "cookies ready"
		if self.config.twikit_username and self.config.twikit_password:
			if self.config.twikit_totp_secret:
				return "credentials + totp configured"
			return "credentials configured"
		return "not configured"

	def authorize_chat(self, chat_id: int, chat_type: str) -> bool:
		allowed_chat_id = self.allowed_chat_id()
		if (
			allowed_chat_id is None
			and self.config.allow_first_private_chat
			and chat_type == ChatType.PRIVATE
		):
			self.state.bind_first_chat(chat_id)
			LOGGER.info(
				"Bound first private chat %s as allowed Telegram recipient",
				chat_id,
			)
			return True
		return chat_id == allowed_chat_id

	async def generate_reply(self, user_text: str) -> str:
		context = self.state.get_conversation_context()
		self.state.add_conversation("user", user_text)
		response = await self.gemini.reply(user_text, context=context)
		response = normalize_space(response)
		self.state.add_conversation("assistant", response)
		return response

	async def generate_tweet_draft(
		self,
	) -> tuple[list[str], list[dict[str, str]]]:
		headlines = await asyncio.to_thread(
			fetch_headlines, self.config.rss_urls,
		)
		context = self.state.get_conversation_context()
		if not headlines:
			thread_posts = fallback_thread(
				[], self.config.trend_topics, self.config.thread_post_count,
			)
		else:
			try:
				raw_thread = await self.gemini.draft_thread(
					headlines, self.config.trend_topics, context=context,
				)
				parsed_posts = parse_thread_posts(
					raw_thread, limit=THREAD_DRAFT_BODY_LIMIT,
				)
				thread_posts = finalize_thread_posts(
					parsed_posts[: self.config.thread_post_count],
					topics=self.config.trend_topics,
					headlines=headlines,
				)
			except Exception:
				LOGGER.warning(
					"Gemini thread drafting failed, "
					"using deterministic fallback",
					exc_info=True,
				)
				thread_posts = fallback_thread(
					headlines,
					self.config.trend_topics,
					self.config.thread_post_count,
				)

		self.state.set_last_thread_draft(thread_posts, headlines)
		self.state.add_conversation(
			"system",
			f"Draft thread generated: {len(thread_posts)} posts",
		)
		return thread_posts, headlines

	async def generate_topic_draft(
		self, topic: str,
	) -> tuple[list[str], bytes | None]:
		try:
			raw_thread = await self.gemini.generate_topic_post(
				topic, with_math=True,
			)
			parsed_posts = parse_thread_posts(
				raw_thread, limit=THREAD_DRAFT_BODY_LIMIT,
			)
			thread_posts = finalize_thread_posts(
				parsed_posts[: self.config.thread_post_count],
				topics=self.config.trend_topics,
			)
		except Exception:
			LOGGER.warning(
				"Gemini topic post generation failed for '%s'",
				topic,
				exc_info=True,
			)
			thread_posts = [
				f"1/1 A deep dive into {topic} coming soon. "
				"Stay tuned for technical insights. "
				"#AI #MachineLearning",
			]

		# Fetch image for the topic
		image_bytes: bytes | None = None
		try:
			image_query = await self.gemini.suggest_image_query(
				thread_posts[0] if thread_posts else topic,
			)
			image_bytes = await asyncio.to_thread(
				fetch_image_for_topic,
				image_query,
				self.config.google_cse_key,
				self.config.google_cse_cx,
			)
		except Exception:
			LOGGER.debug(
				"Image fetch failed for topic '%s'", topic, exc_info=True,
			)

		self.state.set_last_thread_draft(thread_posts, [])
		self.state.add_conversation(
			"system",
			f"Topic draft generated for '{topic}': "
			f"{len(thread_posts)} posts",
		)
		return thread_posts, image_bytes

	async def generate_original_post(
		self,
	) -> tuple[list[str], bytes | None]:
		try:
			topic = await self.gemini.pick_trending_topic()
		except Exception:
			LOGGER.warning(
				"Could not pick trending topic from Gemini",
				exc_info=True,
			)
			topic = "transformer attention mechanisms"
		LOGGER.info(
			"Generating original educational post on: %s", topic,
		)
		return await self.generate_topic_draft(topic)

	async def maybe_post_latest(
		self, image_bytes: bytes | None = None,
	) -> dict[str, Any]:
		posts = self.state.last_draft_posts()
		if not posts:
			posts, _ = await self.generate_tweet_draft()

		try:
			poster = self._build_poster()
			result = await poster.post(posts, image_bytes=image_bytes)
		except Exception as exc:
			LOGGER.exception("Tweet action failed")
			error_details = describe_post_error(exc)
			result = {
				"mode": self.config.twitter_mode,
				"status": error_details["status"],
				"posted_at": utc_now_iso(),
				"text": "\n\n".join(posts),
				"posts": posts,
				"post_count": len(posts),
				"error": error_details["error"],
			}
			if error_details.get("recovery_hint"):
				result["recovery_hint"] = error_details["recovery_hint"]
		self.state.set_last_post_result(result)
		self.state.add_post_history(posts, result)
		self.state.add_conversation(
			"system",
			f"Posted thread: {result.get('status', 'unknown')}",
		)
		return result

	async def send_startup_notice(self, app: Application) -> None:
		chat_id = self.allowed_chat_id()
		if chat_id is None:
			return
		try:
			await app.bot.send_message(
				chat_id=chat_id,
				text=(
					"OpenClaw Lite is online on Raspberry Pi.\n"
					"Commands: /status, /tweetdraft, /postlatest, /postit, "
					"/makepost <topic>, /history, /help"
				),
			)
		except Exception:
			LOGGER.warning(
				"Could not send startup notice to Telegram",
				exc_info=True,
			)

	async def notify_draft(
		self,
		app: Application,
		draft_posts: list[str],
		headlines: list[dict[str, str]],
		scheduled: bool,
		has_image: bool = False,
	) -> None:
		chat_id = self.allowed_chat_id()
		if chat_id is None:
			return

		headline_lines = "\n".join(
			f"- {item['title']}"
			for item in headlines[:3]
		) or "- No headlines fetched; using fallback draft"

		prefix = (
			"Scheduled thread draft" if scheduled else "Thread draft ready"
		)
		image_line = (
			"\n\nImage: attached to first post" if has_image else ""
		)
		review_line = ""
		if self.config.telegram_review_required:
			if scheduled and self.config.twitter_auto_post:
				review_line = (
					"\n\nScheduled drafting is on, but review first "
					"is also on. Send /postlatest in Telegram after "
					"you verify this thread."
				)
			else:
				review_line = (
					'\n\nReview first is on. Reply "looks good" or '
					'"post it" to publish, or "edit: <new text>" to '
					"replace the draft. Send /postlatest to publish."
				)
		elif scheduled and self.config.twitter_auto_post:
			review_line = (
				"\n\nAuto post is on, so the next scheduled cycle "
				"can publish automatically."
			)

		message = (
			f"{prefix} ({len(draft_posts)} posts):\n\n"
			f"{build_thread_preview(draft_posts)}\n\n"
			f"Sources used:\n{headline_lines}"
			f"{image_line}"
			f"{review_line}"
		)
		try:
			await app.bot.send_message(chat_id=chat_id, text=message)
			self.state.set_pending_action("awaiting_approval")
		except Exception:
			LOGGER.warning(
				"Could not send draft notification to Telegram",
				exc_info=True,
			)

	async def notify_post_result(
		self, app: Application, result: dict[str, Any],
	) -> None:
		chat_id = self.allowed_chat_id()
		if chat_id is None:
			return
		status = result.get("status", "unknown")
		message = (
			f"X thread action finished: {status}. "
			f"Mode: {result.get('mode', 'unknown')}."
		)
		post_count = result.get("post_count")
		if post_count:
			message += f" Posts: {post_count}."
		if result.get("id"):
			message += f" Root id: {result['id']}."
		if result.get("url"):
			message += f" URL: {result['url']}."
		error = normalize_space(str(result.get("error", "")))
		if error:
			message += f" Error: {error[:180]}."
		recovery_hint = normalize_space(
			str(result.get("recovery_hint", "")),
		)
		if recovery_hint:
			message += f" {recovery_hint}"
		elif error and self.config.twitter_mode == "twikit":
			message += (
				" If X keeps failing later, refresh the saved "
				"browser-derived cookie session on the Pi."
			)
		try:
			await app.bot.send_message(chat_id=chat_id, text=message)
			self.state.set_pending_action(None)
		except Exception:
			LOGGER.warning(
				"Could not send post result to Telegram",
				exc_info=True,
			)

	async def scheduled_cycle(
		self, app: Application, cycle_type: str = "report",
	) -> None:
		if cycle_type == "original":
			draft_posts, image_bytes = await self.generate_original_post()
			headlines: list[dict[str, str]] = []
		else:
			draft_posts, headlines = await self.generate_tweet_draft()
			image_bytes = None
			# Also try to get an image for news reports
			if draft_posts:
				try:
					image_query = await self.gemini.suggest_image_query(
						draft_posts[0],
					)
					image_bytes = await asyncio.to_thread(
						fetch_image_for_topic,
						image_query,
						self.config.google_cse_key,
						self.config.google_cse_cx,
					)
				except Exception:
					LOGGER.debug(
						"Image fetch failed for scheduled report",
						exc_info=True,
					)

		await self.notify_draft(
			app, draft_posts, headlines,
			scheduled=True, has_image=image_bytes is not None,
		)

		if self.config.telegram_review_required:
			return
		if self.config.twitter_auto_post:
			result = await self.maybe_post_latest(image_bytes=image_bytes)
			await self.notify_post_result(app, result)


# ---------------------------------------------------------------------------
# Telegram handlers
# ---------------------------------------------------------------------------

async def ensure_authorized(
	update: Update, context: ContextTypes.DEFAULT_TYPE,
) -> bool:
	service: BotService = context.application.bot_data["service"]
	chat = update.effective_chat
	message = update.effective_message
	if chat is None:
		return False
	if service.authorize_chat(chat.id, chat.type):
		return True

	if message is not None:
		await message.reply_text(
			"This bot is restricted to the configured Telegram chat.",
		)
	return False


async def handle_start(
	update: Update, context: ContextTypes.DEFAULT_TYPE,
) -> None:
	if not await ensure_authorized(update, context):
		return
	message = update.effective_message
	if message is None:
		return
	await message.reply_text(
		"OpenClaw Lite is online.\n\n"
		"Commands:\n"
		"/status - Bot status\n"
		"/tweetdraft - Generate a new thread draft\n"
		"/postlatest - Publish the current draft\n"
		"/postit - Alias for /postlatest\n"
		"/makepost <topic> - Generate post about a topic\n"
		"/history - Show last 5 posts\n"
		"/help - Show all commands\n\n"
		'You can also say "make post on <topic>" or '
		'"post about <topic>".'
	)


async def handle_help(
	update: Update, context: ContextTypes.DEFAULT_TYPE,
) -> None:
	if not await ensure_authorized(update, context):
		return
	message = update.effective_message
	if message is None:
		return
	await message.reply_text(
		"OpenClaw Lite commands:\n\n"
		"/start - Startup message\n"
		"/status - Bot status and config\n"
		"/tweetdraft - Generate a fresh thread draft from "
		"RSS headlines\n"
		"/postlatest - Publish the current queued draft to X\n"
		"/postit - Alias for /postlatest\n"
		"/makepost <topic> - Generate an educational thread "
		"about a specific topic\n"
		"/history - Show last 5 post summaries\n"
		"/help - This help message\n\n"
		"Conversation commands:\n"
		'- Reply "looks good" or "post it" or "approve" to '
		"publish the current draft\n"
		'- Reply "edit: <new text>" to replace the draft\n'
		'- Say "make post on VAE" or "post about transformers" '
		"to generate a topic post\n"
		"- Any other text gets a Gemini-powered reply"
	)


async def handle_status(
	update: Update, context: ContextTypes.DEFAULT_TYPE,
) -> None:
	if not await ensure_authorized(update, context):
		return
	service: BotService = context.application.bot_data["service"]
	message = update.effective_message
	if message is None:
		return

	draft = service.state.last_draft()
	post_result = service.state.last_post_result()
	lines = [
		"OpenClaw Lite status:",
		f"- Model: {service.config.gemini_model}",
		f"- Thread size: {service.config.thread_post_count} posts",
		f"- Twitter mode: {service.config.twitter_mode}",
		f"- X auth: {service.x_auth_status()}",
		(
			f"- Auto post: "
			f"{'queued after review' if service.config.twitter_auto_post and service.config.telegram_review_required else ('on' if service.config.twitter_auto_post else 'off')}"
		),
		(
			f"- Review first: "
			f"{'on' if service.config.telegram_review_required else 'off'}"
		),
		f"- Allowed chat: {service.allowed_chat_id() or 'not bound yet'}",
		(
			f"- Last draft: "
			f"{draft.get('created_at') if draft else 'none'}"
		),
		(
			f"- Last post: "
			f"{post_result.get('posted_at') if post_result else 'none'}"
		),
		f"- Daily report hour: {service.config.daily_report_hour}:00",
		(
			f"- Daily original hour: "
			f"{service.config.daily_original_hour}:00"
		),
		f"- Pending action: {service.state.pending_action() or 'none'}",
	]
	await message.reply_text("\n".join(lines))


async def handle_tweetdraft(
	update: Update, context: ContextTypes.DEFAULT_TYPE,
) -> None:
	if not await ensure_authorized(update, context):
		return
	service: BotService = context.application.bot_data["service"]
	message = update.effective_message
	if message is None:
		return

	await message.reply_text(
		"Generating a fresh long-form X thread draft...",
	)
	draft_posts, headlines = await service.generate_tweet_draft()
	await service.notify_draft(
		context.application, draft_posts, headlines, scheduled=False,
	)


async def handle_postlatest(
	update: Update, context: ContextTypes.DEFAULT_TYPE,
) -> None:
	if not await ensure_authorized(update, context):
		return
	service: BotService = context.application.bot_data["service"]
	message = update.effective_message
	if message is None:
		return

	await message.reply_text("Publishing the current queued X thread...")
	image_bytes = context.application.bot_data.get("pending_image")
	result = await service.maybe_post_latest(image_bytes=image_bytes)
	context.application.bot_data.pop("pending_image", None)
	await service.notify_post_result(context.application, result)


async def handle_makepost(
	update: Update, context: ContextTypes.DEFAULT_TYPE,
) -> None:
	if not await ensure_authorized(update, context):
		return
	service: BotService = context.application.bot_data["service"]
	message = update.effective_message
	if message is None:
		return

	topic = " ".join(context.args) if context.args else ""
	topic = normalize_space(topic)
	if not topic:
		await message.reply_text(
			"Usage: /makepost <topic>\n"
			"Example: /makepost VAE autoencoders",
		)
		return

	await message.reply_text(
		f"Generating an educational thread about: {topic}...",
	)
	draft_posts, image_bytes = await service.generate_topic_draft(topic)

	# Send image preview to Telegram if available
	if image_bytes:
		try:
			import io
			await context.application.bot.send_photo(
				chat_id=update.effective_chat.id,
				photo=io.BytesIO(image_bytes),
				caption=f"Image for topic: {topic}",
			)
		except Exception:
			LOGGER.debug(
				"Could not send image preview to Telegram",
				exc_info=True,
			)

	await service.notify_draft(
		context.application, draft_posts, [],
		scheduled=False, has_image=image_bytes is not None,
	)
	# Store image bytes reference in bot_data for posting
	context.application.bot_data["pending_image"] = image_bytes


async def handle_history(
	update: Update, context: ContextTypes.DEFAULT_TYPE,
) -> None:
	if not await ensure_authorized(update, context):
		return
	service: BotService = context.application.bot_data["service"]
	message = update.effective_message
	if message is None:
		return

	history = service.state.get_post_history(limit=5)
	if not history:
		await message.reply_text("No post history yet.")
		return

	lines: list[str] = ["Last 5 posts:\n"]
	for idx, entry in enumerate(reversed(history), start=1):
		ts = entry.get("timestamp", "unknown")
		result = entry.get("result", {})
		status = result.get("status", "unknown")
		mode = result.get("mode", "unknown")
		post_count = result.get("post_count", 0)
		url = result.get("url", "")
		posts = entry.get("posts", [])
		preview = (
			normalize_space(posts[0])[:80] + "..."
			if posts else "no preview"
		)
		line = f"{idx}. [{ts}] {status} ({mode}, {post_count} posts)"
		if url:
			line += f"\n   {url}"
		line += f"\n   {preview}"
		lines.append(line)

	await message.reply_text("\n".join(lines))


async def handle_text(
	update: Update, context: ContextTypes.DEFAULT_TYPE,
) -> None:
	if not await ensure_authorized(update, context):
		return
	message = update.effective_message
	if message is None or not message.text:
		return

	user_text = normalize_space(message.text)
	lowered = user_text.lower()
	service: BotService = context.application.bot_data["service"]
	pending = service.state.pending_action()

	# Handle approval flow
	if pending == "awaiting_approval":
		if lowered in {
			"looks good", "post it", "approve",
			"lgtm", "yes", "go", "send it",
		}:
			service.state.set_pending_action(None)
			await message.reply_text("Publishing the current draft...")
			image_bytes = context.application.bot_data.get(
				"pending_image",
			)
			result = await service.maybe_post_latest(
				image_bytes=image_bytes,
			)
			context.application.bot_data.pop("pending_image", None)
			await service.notify_post_result(
				context.application, result,
			)
			return

		if lowered.startswith("edit:"):
			new_text = normalize_space(user_text[5:])
			if new_text:
				# Replace the draft with user's edited version
				new_posts = [
					normalize_space(p)
					for p in new_text.split("\n\n")
					if normalize_space(p)
				]
				if not new_posts:
					new_posts = [new_text]
				service.state.set_last_thread_draft(
					new_posts, service.state.last_headlines(),
				)
				service.state.set_pending_action("awaiting_approval")
				preview = build_thread_preview(new_posts)
				await message.reply_text(
					f"Draft replaced:\n\n{preview}\n\n"
					'Reply "post it" to publish or edit again.',
				)
				return
			await message.reply_text(
				"Please provide text after 'edit:'. "
				"Example: edit: New post text here",
			)
			return

		if lowered in {"no", "cancel", "reject", "discard"}:
			service.state.set_pending_action(None)
			context.application.bot_data.pop("pending_image", None)
			await message.reply_text(
				"Draft discarded. Generate a new one with "
				"/tweetdraft or /makepost <topic>.",
			)
			return

	# Handle edit confirmation flow
	if pending == "awaiting_edit_confirm":
		if lowered in {"yes", "y"}:
			# The replacement text was stored temporarily
			replacement = context.application.bot_data.get(
				"pending_replacement",
			)
			if replacement:
				new_posts = [
					normalize_space(p)
					for p in replacement.split("\n\n")
					if normalize_space(p)
				]
				if not new_posts:
					new_posts = [replacement]
				service.state.set_last_thread_draft(
					new_posts, service.state.last_headlines(),
				)
				context.application.bot_data.pop(
					"pending_replacement", None,
				)
				service.state.set_pending_action("awaiting_approval")
				preview = build_thread_preview(new_posts)
				await message.reply_text(
					f"Draft replaced:\n\n{preview}\n\n"
					'Reply "post it" to publish.',
				)
				return
		service.state.set_pending_action(None)
		context.application.bot_data.pop("pending_replacement", None)
		await message.reply_text("Edit cancelled.")
		return

	# Detect topic-request patterns
	topic_match = TOPIC_REQUEST_PATTERN.search(user_text)
	if topic_match:
		topic = normalize_space(topic_match.group(1))
		if topic:
			await message.reply_text(
				f"Generating an educational thread about: {topic}...",
			)
			draft_posts, image_bytes = (
				await service.generate_topic_draft(topic)
			)
			if image_bytes:
				try:
					import io
					await context.application.bot.send_photo(
						chat_id=update.effective_chat.id,
						photo=io.BytesIO(image_bytes),
						caption=f"Image for topic: {topic}",
					)
				except Exception:
					LOGGER.debug(
						"Could not send image preview to Telegram",
						exc_info=True,
					)
			await service.notify_draft(
				context.application, draft_posts, [],
				scheduled=False, has_image=image_bytes is not None,
			)
			context.application.bot_data["pending_image"] = image_bytes
			return

	# Simple greetings
	if lowered in {"hi", "high", "hello", "hey"}:
		await message.reply_text(
			"OpenClaw Lite is online on Raspberry Pi.",
		)
		return

	# If we're awaiting approval and user sent something long
	if pending == "awaiting_approval" and len(user_text) > 50:
		context.application.bot_data["pending_replacement"] = user_text
		service.state.set_pending_action("awaiting_edit_confirm")
		await message.reply_text(
			"Do you want to replace the current draft "
			"with this text? Reply yes/no",
		)
		return

	# Default: Gemini reply
	try:
		reply = await service.generate_reply(user_text)
	except Exception:
		LOGGER.exception("Gemini reply generation failed")
		await message.reply_text(
			"I am online, but Gemini is temporarily unavailable.",
		)
		return

	await message.reply_text(reply)


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------

async def scheduler_loop(app: Application) -> None:
	service: BotService = app.bot_data["service"]
	report_hour = service.config.daily_report_hour
	original_hour = service.config.daily_original_hour
	last_report_date: str | None = None
	last_original_date: str | None = None

	await asyncio.sleep(45)
	while True:
		try:
			now = datetime.now(timezone.utc)
			current_hour = now.hour
			today = now.strftime("%Y-%m-%d")

			# Daily news report
			if current_hour == report_hour and last_report_date != today:
				LOGGER.info(
					"Running scheduled daily news report cycle",
				)
				await service.scheduled_cycle(
					app, cycle_type="report",
				)
				last_report_date = today

			# Daily original content
			if (
				current_hour == original_hour
				and last_original_date != today
			):
				LOGGER.info(
					"Running scheduled daily original content cycle",
				)
				await service.scheduled_cycle(
					app, cycle_type="original",
				)
				last_original_date = today

		except asyncio.CancelledError:
			raise
		except Exception:
			LOGGER.exception("Scheduled cycle failed")

		# Check every 10 minutes
		await asyncio.sleep(600)


async def post_init(app: Application) -> None:
	service: BotService = app.bot_data["service"]
	app.bot_data["scheduler_task"] = asyncio.create_task(
		scheduler_loop(app),
	)
	app.bot_data["pending_image"] = None
	await service.send_startup_notice(app)


async def post_shutdown(app: Application) -> None:
	task: asyncio.Task[Any] | None = app.bot_data.get("scheduler_task")
	if task is None:
		return
	task.cancel()
	try:
		await task
	except asyncio.CancelledError:
		pass


def main() -> None:
	configure_logging()
	config = AppConfig.from_env()
	state = StateStore(config.state_file)
	service = BotService(config, state)

	application = (
		ApplicationBuilder()
		.token(config.telegram_bot_token)
		.post_init(post_init)
		.post_shutdown(post_shutdown)
		.build()
	)

	application.bot_data["service"] = service
	application.add_handler(CommandHandler("start", handle_start))
	application.add_handler(CommandHandler("status", handle_status))
	application.add_handler(CommandHandler("help", handle_help))
	application.add_handler(
		CommandHandler("tweetdraft", handle_tweetdraft),
	)
	application.add_handler(
		CommandHandler("postlatest", handle_postlatest),
	)
	application.add_handler(CommandHandler("postit", handle_postlatest))
	application.add_handler(
		CommandHandler("makepost", handle_makepost),
	)
	application.add_handler(CommandHandler("history", handle_history))
	application.add_handler(
		MessageHandler(
			filters.TEXT & ~filters.COMMAND, handle_text,
		),
	)

	application.run_polling(
		drop_pending_updates=False, allowed_updates=Update.ALL_TYPES,
	)


if __name__ == "__main__":
	main()
