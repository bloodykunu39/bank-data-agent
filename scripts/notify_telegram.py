"""Send a formatted message to the user's Telegram chat (used by the work-auditor subagent).

Reads bot_token and user_id from id.json in the repo root (git-ignored; never commit it).
Messages use Telegram HTML: <b>, <i>, <u>, <code>, <pre>, <blockquote>. Escape & < > in
plain text as &amp; &lt; &gt;. If Telegram rejects the HTML, the message is resent as plain
text so a report is never lost.

    cat report.html | python scripts/notify_telegram.py -
    python scripts/notify_telegram.py --plain "short text"
"""
import html
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

CONFIG = Path(__file__).resolve().parent.parent / "id.json"
LIMIT = 3900  # Telegram allows 4096 characters per message


def _chunks(text: str) -> list[str]:
    """Split on blank lines / line ends so HTML tags are not cut in half."""
    parts, cur = [], ""
    for line in text.splitlines(keepends=True):
        if len(cur) + len(line) > LIMIT and cur:
            parts.append(cur)
            cur = ""
        cur += line
    return parts + [cur] if cur else parts


def _post(url: str, chat_id: str, text: str, parse_mode: str | None) -> int:
    fields = {"chat_id": chat_id, "text": text, "disable_web_page_preview": "true"}
    if parse_mode:
        fields["parse_mode"] = parse_mode
    try:
        with urllib.request.urlopen(url, data=urllib.parse.urlencode(fields).encode(), timeout=20) as r:
            return 200 if json.load(r).get("ok") else 500
    except urllib.error.HTTPError as e:  # report the status only: the URL contains the token
        return e.code
    except urllib.error.URLError as e:
        sys.exit(f"telegram: network error ({e.reason})")


def send(text: str, plain: bool = False) -> bool:
    """Returns True if every part was sent with formatting, False if any fell back to plain text."""
    cfg = json.loads(CONFIG.read_text())
    url = f"https://api.telegram.org/bot{cfg['bot_token']}/sendMessage"
    chat_id = str(cfg["user_id"])
    formatted = True
    for chunk in _chunks(text):
        status = _post(url, chat_id, chunk, None if plain else "HTML")
        if status == 400 and not plain:  # malformed HTML: send the readable plain-text version
            status, formatted = _post(url, chat_id, html.unescape(re.sub(r"<[^>]+>", "", chunk)), None), False
        if status != 200:
            sys.exit(f"telegram: HTTP {status}")
    return formatted


if __name__ == "__main__":
    args = sys.argv[1:]
    plain = "--plain" in args
    args = [a for a in args if a != "--plain"]
    text = sys.stdin.read() if not args or args == ["-"] else " ".join(args)
    ok = send(text.strip() or "(empty message)", plain)
    print("sent" if ok or plain else "sent, but as plain text: Telegram rejected the HTML (check escaping of & < >)")
