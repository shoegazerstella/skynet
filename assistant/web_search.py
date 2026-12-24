"""Web searches such as "on Safari search the weather in Milan", for assist.py and hands_free.py.

Opens a Google results page in the browser, or Wikipedia when you name it. The words you search for go to that site,
as when you type them there.
"""
from __future__ import annotations

import re
from urllib.parse import quote_plus

from mac_ui import run_open
from menus import BROWSERS
from open_app import ALIASES, _key, installed_apps

URL = "https://www.google.com/search?q="
WIKIPEDIA = "https://en.wikipedia.org/w/index.php?search="      # opens the article when the name is exact
SEARCH = re.compile(r"(?:search|google|look up)(?: (?:the web|online|google|on google|the internet))?(?: for)?\s+(.+)", re.I)
WEB = re.compile(r"\s+(?:on|in|with|using) (?:google|the web|the internet)$|\s+online$", re.I)
WEB_FIRST = re.compile(r"(?:google\s|search (?:the web|online|google|on google|the internet)\b)", re.I)
WIKI = re.compile(r"(?:search|look up|find)(?: for)?\s+(?P<a>.+?)\s+(?:on|in) (?:the )?wikipedia"
                  r"|(?:search|look on) wikipedia(?: for)?\s+(?P<b>.+)", re.I)
FIELD = re.compile(r"(?:the )?(?:field|bar|box|button|icon)", re.I)


def _app(name, apps):
    key = re.sub(r"^the | (?:app|browser)$", "", _key(name))
    return apps.get(key) or apps.get(ALIASES.get(key, ""))


def is_browser(app):
    return bool(app) and (app[1] or "").lower().startswith(BROWSERS)


def split_app(task, apps=None):
    """("on Safari, new tab") -> (the Safari app, "new tab"). Without such a start: (None, task).

    An unknown name gives (None, None): the task is about something that is not there.
    """
    task = task.strip().rstrip(".!? ")
    m = re.match(r"(?:on|in)\s+(.+)", task, re.I)
    if not m:
        return None, task
    apps = installed_apps() if apps is None else apps
    words = m[1].replace(",", " ").split()
    for n in range(min(4, len(words) - 1), 0, -1):
        app = _app(" ".join(words[:n]), apps)
        if app:
            return app, " ".join(words[n:])
    return None, None


def find(task, app=None, front=None, apps=None):
    """(words to search, browser or None for the default one), or None when it is not a web search.
    For Wikipedia there is a third value, its address.

    A plain "search X" counts only with a browser: named in the task, or `front`, the bundle id in front.
    """
    task = task.strip().rstrip(".!? ")
    wiki = WIKI.fullmatch(task)
    if wiki and (not app or is_browser(app)):
        here = (None, front, None) if front and front.lower().startswith(BROWSERS) else None
        return wiki["a"] or wiki["b"], app or here, WIKIPEDIA
    m = SEARCH.fullmatch(task)
    if not m or FIELD.fullmatch(m[1]):
        return None
    words, web = m[1], bool(WEB_FIRST.match(task))
    last = re.fullmatch(r"(.+)\s+(?:on|in|with|using)\s+(\S+(?: \S+)?)", words, re.I)
    if last and not app:
        named = _app(last[2], installed_apps() if apps is None else apps)
        if is_browser(named):
            app, words = named, last[1]
    if WEB.search(words):
        words, web = WEB.sub("", words), True
    if app and not is_browser(app):
        return None
    if app or web:
        return words, app
    if front and front.lower().startswith(BROWSERS):
        return words, (None, front, None)
    return None


def search(words, app, url=URL):
    run_open(*(["-b", app[1]] if app else []), url + quote_plus(words))
    return f"searched “{words}”"
