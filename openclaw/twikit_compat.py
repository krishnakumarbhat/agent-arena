from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from typing import Any


LEGACY_ON_DEMAND_FILE_REGEX = re.compile(
	r'''['|\"]{1}ondemand\.s['|\"]{1}:\s*['|\"]{1}([\w]*)['|\"]{1}''',
	flags=(re.VERBOSE | re.MULTILINE),
)

CHUNK_NAME_REGEX = re.compile(
	r'''[,\{]\s*"?(\d+)"?\s*:\s*["']ondemand\.s["']''',
	flags=(re.VERBOSE | re.MULTILINE),
)

INDICES_REGEX = re.compile(
	r'''\[(\d+)\],\s*16''',
	flags=(re.VERBOSE | re.MULTILINE),
)

PY39_RUNTIME_PATCHES: dict[str, tuple[tuple[str, str], ...]] = {
	"media.py": (
		(
			"from typing import TYPE_CHECKING\n",
			"from typing import TYPE_CHECKING, Union\n",
		),
		(
			"MEDIA_TYPE = Video | Photo | AnimatedGif\n",
			"MEDIA_TYPE = Union[Video, Photo, AnimatedGif]\n",
		),
	),
	"streaming.py": (
		(
			"from typing import TYPE_CHECKING, AsyncGenerator, NamedTuple\n",
			"from typing import TYPE_CHECKING, AsyncGenerator, NamedTuple, Union\n",
		),
		(
			"StreamEventType = (ConfigEvent | SubscriptionsEvent |\n                   TweetEngagementEvent | DMTypingEvent | DMTypingEvent)\n",
			"StreamEventType = Union[\n\tConfigEvent,\n\tSubscriptionsEvent,\n\tTweetEngagementEvent,\n\tDMTypingEvent,\n\tDMTypingEvent,\n]\n",
		),
	),
	"client/gql.py": (
		(
			"class Endpoint:\n    @staticmethod\n    def url(path):\n        return f'https://{DOMAIN}/i/api/graphql/{path}'\n\n",
			"def url(path):\n    return f'https://{DOMAIN}/i/api/graphql/{path}'\n\n\nclass Endpoint:\n",
		),
	),
}


def ensure_twikit_runtime_compatibility() -> None:
	if sys.version_info >= (3, 10):
		return

	spec = importlib.util.find_spec("twikit")
	if spec is None or not spec.submodule_search_locations:
		return

	package_dir = Path(next(iter(spec.submodule_search_locations)))
	for relative_path, replacements in PY39_RUNTIME_PATCHES.items():
		file_path = package_dir / relative_path
		if not file_path.exists():
			continue

		original_text = file_path.read_text(encoding="utf-8")
		updated_text = original_text
		for old_text, new_text in replacements:
			if old_text in updated_text:
				updated_text = updated_text.replace(old_text, new_text)

		if updated_text != original_text:
			file_path.write_text(updated_text, encoding="utf-8")


def patch_twikit_transaction() -> None:
	ensure_twikit_runtime_compatibility()

	try:
		from twikit.x_client_transaction import transaction
	except ImportError:
		return

	if getattr(transaction, "_openclaw_compat_patched", False):
		return

	async def get_indices(self: Any, home_page_response: Any, session: Any, headers: dict[str, str]) -> tuple[int, list[int]]:
		key_byte_indices: list[str] = []
		response = self.validate_response(home_page_response) or self.home_page_response
		response_str = str(response)

		legacy_match = LEGACY_ON_DEMAND_FILE_REGEX.search(response_str)
		file_hash = legacy_match.group(1) if legacy_match else None

		if file_hash is None:
			chunk_match = CHUNK_NAME_REGEX.search(response_str)
			if chunk_match:
				chunk_id = chunk_match.group(1)
				hash_pattern = re.compile(
					rf'''[,\{{]\s*"?{re.escape(chunk_id)}"?\s*:\s*["']([0-9a-fA-F]+)["']''',
					flags=(re.VERBOSE | re.MULTILINE),
				)
				hash_match = hash_pattern.search(response_str)
				if hash_match:
					file_hash = hash_match.group(1)

		if file_hash is not None:
			on_demand_file_url = f"https://abs.twimg.com/responsive-web/client-web/ondemand.s.{file_hash}a.js"
			on_demand_file_response = await session.request(method="GET", url=on_demand_file_url, headers=headers)
			for item in INDICES_REGEX.finditer(on_demand_file_response.text):
				key_byte_indices.append(item.group(1))

		if not key_byte_indices:
			raise Exception("Couldn't get KEY_BYTE indices")

		parsed_indices = list(map(int, key_byte_indices))
		return parsed_indices[0], parsed_indices[1:]

	transaction.INDICES_REGEX = INDICES_REGEX
	transaction.CHUNK_NAME_REGEX = CHUNK_NAME_REGEX
	transaction.ClientTransaction.get_indices = get_indices
	transaction._openclaw_compat_patched = True