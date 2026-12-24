"""Finds plain text that a task names, such as the title of a song. Used by assist.py when no button has that name.

Lists often show their titles as text, not as links. The model never gets them, because only controls have a letter:
it would choose a neighbor, such as the artist or the "like" button.
"""
from __future__ import annotations

import re

import data_prep as dp
import menus

PLAYERS = ("com.spotify.client", "com.apple.music")      # here a double click on a title plays it
PLAY = re.compile(r"\W*play\s+(.+)", re.I)
ORDINALS = "first second third fourth fifth sixth seventh eighth ninth tenth".split()
NUMBERED = re.compile(rf"(?:the )?(?:({'|'.join(ORDINALS)}|\d+(?:st|nd|rd|th)) (?:song|track|one)"
                      r"|(?:song|track) (?:number )?(\d+))\b", re.I)


def words_of(item):
    node = item["node"]
    return next((v.strip() for v in (node.get("value"), node.get("name"), node.get("description"))
                 if isinstance(v, str) and v.strip()), "")


def texts(tree):
    """Visible text that is not inside a control: a control has its own name."""
    items = dp.flatten(tree)
    out = []
    for i in items:
        if i["role"] not in dp.TEXT_ROLES or not i["box"] or not i["full"] or not words_of(i):
            continue
        if dp.area(i["box"]) < 0.5 * dp.area(i["full"]) or dp.covered(i, items):
            continue
        if any(items[p]["role"] in dp.INTERACTIVE for p in i["path"]):
            continue
        if not any(words_of(o) == words_of(i) and dp.containment(i["box"], o["box"]) > 0.7 for o in out):
            out.append(i)                            # a heading and the text inside it count once
    return out


def same_row(a, b):
    """The middle of one is within the height of the other."""
    (_, a0, _, a1), (_, b0, _, b1) = a["box"], b["box"]
    return b0 <= (a0 + a1) / 2 <= b1 or a0 <= (b0 + b1) / 2 <= a1


def numbered(items):
    """{number: title} for the rows of a list. The title is the first text to the right, a little higher or level."""
    rows = {}
    for n in items:
        if re.fullmatch(r"\d{1,4}", words_of(n)):
            x, y0, y1 = n["box"][2], n["box"][1], n["box"][3]
            right = [t for t in items if t is not n and t["box"][0] >= x and t["box"][1] <= y1 + 4 and t["box"][3] >= y0 - 14
                     and re.search(r"[^\W\d]", words_of(t))]
            if right:
                left = min(t["box"][0] for t in right)
                title = min((t for t in right if t["box"][0] < left + 12), key=lambda t: t["box"][1])
                rows.setdefault(int(words_of(n)), []).append(title)
    return {n: t[0] for n, t in rows.items() if len(t) == 1}


def near_name(title, name, tree):
    """True when something with this name is next to the title, as the artist is."""
    x0, y0, x1, y1 = title["box"]
    for i in dp.flatten(tree):
        b = i["box"]
        if b and y0 - 5 <= b[1] <= y1 + 30 and b[0] < x1 + 400 and b[2] > x0 and menus.norm(name) in menus.norm(words_of(i)):
            return True
    return False


def find(task, tree, bundle):
    """(text element, True to double click it), or None unless exactly one is meant."""
    items = texts(tree)
    play = PLAY.match(task) if (bundle or "").lower().startswith(PLAYERS) else None
    if not play:
        if PLAY.match(task):
            return None                              # elsewhere a click on a title may not play it
        wanted = menus.phrases(task)
        hits = [i for i in items if menus.norm(words_of(i)) in wanted]
        return (hits[0], False) if len(hits) == 1 else None
    rows = numbered(items)
    said = play[1].strip().rstrip(".!? ")
    number = NUMBERED.match(said)
    if number:
        n = number[2] or re.sub(r"\D", "", number[1]) or ORDINALS.index(number[1].lower()) + 1
        return (rows[int(n)], True) if int(n) in rows else None
    said = re.sub(r"^(?:the )?(?:song|track) (?:called |named )?", "", said, flags=re.I) or said
    title, _, artist = said.rpartition(" by ")
    for name, who in ((said, ""), (title, artist)):
        hits = [i for i in items if name and menus.norm(words_of(i)) == menus.norm(name)]
        if who:
            hits = [i for i in hits if near_name(i, who, tree)]
        listed = [i for i in hits if any(i is t for t in rows.values())]     # not the title in the player below
        hits = listed or hits
        if len(hits) == 1:
            return hits[0], True
    return None
