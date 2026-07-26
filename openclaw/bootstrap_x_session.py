from __future__ import annotations

import asyncio
import os
from getpass import getpass
from pathlib import Path
from typing import cast

from twikit_compat import patch_twikit_transaction


def looks_like_shell_command(value: str) -> bool:
	text = value.strip()
	if not text:
		return False
	return (
		"bootstrap_x_session.py" in text
		or text.startswith("python ")
		or text.startswith("python3 ")
		or text.startswith("/home/")
	)


def prompt_value(name: str, label: str, secret: bool = False, optional: bool = False) -> str | None:
	while True:
		value = os.getenv(name, "").strip()
		if value:
			return value
		prompt = f"{label}: "
		if secret:
			value = getpass(prompt)
		else:
			value = input(prompt).strip()

		if not value and optional:
			return None
		if not value:
			raise RuntimeError(f"Missing required value for {name}")
		if name == "TWIKIT_USERNAME" and looks_like_shell_command(value):
			print("That looks like the command to run the script. Enter only your X username or login email.")
			continue
		return value


async def main() -> None:
	patch_twikit_transaction()
	try:
		from twikit import Client
	except ImportError as exc:
		raise RuntimeError("twikit is not installed in this environment") from exc

	username = cast(str, prompt_value("TWIKIT_USERNAME", "X username or email"))
	email = prompt_value("TWIKIT_EMAIL", "X email (optional, press Enter to skip)", optional=True)
	password = cast(str, prompt_value("TWIKIT_PASSWORD", "X password", secret=True))
	totp_secret = os.getenv("TWIKIT_TOTP_SECRET", "").strip() or None
	cookies_path = Path(os.getenv("TWIKIT_COOKIES_PATH", "./state/twikit-cookies.json")).expanduser().resolve()
	cookies_path.parent.mkdir(parents=True, exist_ok=True)

	client = Client("en-US")
	await client.login(
		auth_info_1=username,
		auth_info_2=email or username,
		password=password,
		totp_secret=totp_secret,
		cookies_file=str(cookies_path),
	)
	try:
		settings, _ = await client.v11.settings()
		screen_name = settings.get("screen_name")
	except Exception:
		screen_name = None

	if screen_name:
		print(f"Saved X session for @{screen_name} to {cookies_path}")
	else:
		print(f"Saved X session to {cookies_path}")


if __name__ == "__main__":
	asyncio.run(main())