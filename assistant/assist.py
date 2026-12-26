"""One-click assistant: say what you want, see the chosen element, confirm, and it clicks.

  python assistant/assist.py                       use the window behind this terminal, ask for tasks
  python assistant/assist.py --app Safari          use the front window of one app
  python assistant/assist.py --dry-run             only highlight, never click
  python assistant/assist.py --voice               hands-free: keeps listening, in English
  python assistant/assist.py --model FOLDER        use another model; the first start downloads the trained one

Typed tasks: every action needs your confirmation. With --voice it acts alone unless the action looks
risky, and moving the mouse stops it at once (hands_free.py).
Everything runs on this Mac: screenshots are not sent anywhere or kept.
"""
from __future__ import annotations

import argparse
import random
import re
import sys
import time

import data_prep as dp
import dialog
from data_prep import MAX_CANDIDATES, NONE, Skip

RISKY = {"delete", "remove", "erase", "trash", "discard", "reset", "send", "submit", "post", "publish", "share",
         "buy", "purchase", "pay", "order", "subscribe", "checkout", "transfer", "allow", "authorize", "install",
         "uninstall", "overwrite", "replace", "quit", "logout", "sign", "log", "unsubscribe", "accept", "agree",
         "elimina", "cancella", "rimuovi", "cestino", "svuota", "invia", "pubblica", "condividi", "acquista", "compra",
         "paga", "ordina", "abbonati", "trasferisci", "consenti", "autorizza", "installa", "sostituisci", "esci",
         "accetta", "accetto", "ripristina", "revert", "empty", "clear", "vuota"}


def label(node):
    for v in (node.get("name"), node.get("description"), node.get("value"), node.get("role_description")):
        if isinstance(v, str) and v.strip():
            return " ".join(v.split())[:80]
    return "(no name)"


def is_risky(task, node):
    texts = [str(node.get(k) or "").strip() for k in ("name", "description", "value")]
    if not any(texts):
        return True                     # nothing says what it does
    text = " ".join(texts + [dp.spoken_name(node), task])       # also the name that the model sees
    return bool(RISKY & set(dp.norm_text(text).split()))


def find_candidates(tree):
    """Interactive, visible, enabled elements without overlapping duplicates."""
    window = dp.node_box(tree)
    items = dp.flatten(tree)
    pool = [i for i in items if dp.usable(i, window) and not dp.covered(i, items)
            and i["node"].get("enabled", True) and not i["node"].get("secure")]
    kept = []
    for it in sorted(pool, key=lambda i: dp.area(i["box"])):
        if all(dp.containment(it["box"], k["box"]) < 0.3 for k in kept):
            kept.append(it)
    texts = [i["box"] for i in items if i["role"] in dp.TEXT_ROLES and i["box"]]
    return window, kept, texts


def choose(img, window, items, texts, score, rng=None, names=False):
    """Pick one element, or None. `score(image, letters)` returns {letter or "0": probability}.

    The model sees at most 24 tags at a time, as in training. With more elements, each group
    has its own round and the winners meet in a final one. log["ranked"] has every element seen, with its last
    probability, the most likely first. With `names`, score also gets {letter: description of the element}.
    """
    rng = rng or random.Random(0)
    log = {"rounds": 0, "undrawable": [], "ranked": []}
    seen = {}

    def one_round(group):
        """One look of the model at as many elements of the group as fit. Returns (winner or None, confidence, rest)."""
        group, rest = list(group), []
        while group:
            boxes = dp.scale_boxes([i["box"] for i in group], window, img.size)
            others = dp.scale_boxes([i["box"] for i in items if not any(i is g for g in group)], window, img.size)
            letters = rng.sample(dp.LETTERS, len(group))
            try:
                tagged = dp.draw_tags(img, list(zip(letters, boxes)), dp.scale_boxes(texts, window, img.size), others)
            except Skip as e:                       # this tag has no free place next to the others: later
                rest.append(group.pop(e.args[1]))
                continue
            log["rounds"] += 1
            said = ({l: dp.describe(i["node"]) for i, l in zip(group, letters)},) if names else ()
            p = score(tagged, sorted(letters), *said)
            best = max(p, key=p.get)
            seen.update({id(i): (i, p[l]) for i, l in zip(group, letters)})
            log["ranked"] = sorted(seen.values(), key=lambda s: -s[1])
            return (None if best == NONE else group[letters.index(best)]), p[best], rest
        return None, None, rest                     # not even one tag fits

    pool = list(items)
    rng.shuffle(pool)
    while pool:
        size, todo, results = len(pool), pool, []
        while todo:
            winner, sure, rest = one_round(todo[:MAX_CANDIDATES])
            todo = todo[MAX_CANDIDATES:]
            if sure is None:
                log["undrawable"] += rest
            else:
                results.append((winner, sure))
                todo = todo + rest
        winners = [r for r in results if r[0] is not None]
        if not winners:
            return None, min((c for _, c in results), default=0.0), log
        if len(results) == 1 or len(winners) == 1:
            return winners[0][0], winners[0][1], log
        if len(winners) == size:                    # no progress: tags cannot be drawn together
            best = max(winners, key=lambda r: r[1])
            return best[0], best[1], log
        pool = [w for w, _ in winners]
    return None, 0.0, log


def confirm(risky, ask=input):
    """True only for an explicit yes. Risky actions need the whole word."""
    if risky:
        return ask('This may send, delete, buy or change something. Type "yes" to click: ').strip().lower() == "yes"
    return ask("Click it? [y/N] ").strip().lower() in ("y", "yes")


def make_score(dm, task):
    import numpy as np
    import tempfile
    from metrics import predict_from_logits

    def score(image, letters, names=None):
        with tempfile.NamedTemporaryFile(suffix=".png") as f:
            image.save(f.name)
            logits = np.array(dm.answer_logits({"path": f.name, "task": task, "names": names}))
        record = {"file_name": "", "letters": letters}
        return {o: predict_from_logits(logits, {**record, "answer": o}, dm.token_ids)["p_correct"]
                for o in [*letters, NONE]}
    return score


def run_open(app, dry_run, ask=input, opener=None):
    """Open an app after an explicit yes."""
    import open_app
    shown, bundle, _ = app
    if open_app.blocked(bundle):
        print(f"{shown} is on the never-act list. Open it yourself.")
    elif dry_run:
        print(f"Test mode: this would open {shown}. Nothing was opened.")
    elif ask(f"Open {shown}? [y/N] ").strip().lower() in ("y", "yes"):
        (opener or open_app.open_app)(app)
        print(f"Opened {shown}. Click its window, then come back here for the next task.")
    else:
        print("Nothing was opened.")


def decide(task, a, dm, forward=False, near=None):
    """Choose an element for the task. Prints the choice; returns None when nothing fits.

    `near` is a list that receives (name, choice) for the elements to propose when the choice is not good enough.
    """
    import mac_ui as ui
    import menus
    import visible_text
    window = ui.pick_window(a.app)
    if forward:
        window = ui.bring_forward(window)
    t = time.time()
    tree = ui.read_tree(window)
    box, items, texts = find_candidates(tree)
    if not items:
        print(f"No clickable elements found in {window['app']}. Some apps do not expose them.")
        return None

    def on_the_screen(item):
        ox, oy = window["box"][:2]
        full, visible = (tuple(v + (ox, oy)[i % 2] for i, v in enumerate(item[k])) for k in ("full", "box"))
        return {"window": window, "node": item["node"], "full": full, "visible": visible}
    everything, app_texts = items, menus.app_texts(window)
    exact = menus.named(task, [i["node"] for i in items], *app_texts)
    like = 1.0
    if not exact:
        found, like = dialog.clear(task, items, *app_texts)
        exact = [i["node"] for i in found]
    text = None if exact else visible_text.find(task, tree, window["bundle"])
    if text:
        print(f"{window['app']}: found the text on screen, without the model")
        print(f'Choice: "{label(text[0]["node"])}" (text), confidence 100%')
        return {**on_the_screen(text[0]), "confidence": 1.0, "same_name": False, "twice": text[1]}
    if exact:                                        # said by name: the model only chooses between equal names
        items = [i for i in items if any(i["node"] is n for n in exact)]
    if len(exact) == 1:
        choice, confidence, log = items[0], like, {"undrawable": []}
        print(f"{window['app']}: found by its name, without the model")
    else:
        img = dp.fit_image(ui.capture(window), a.max_side)
        t_read = time.time() - t
        choice, confidence, log = choose(img, box, items, texts, make_score(dm, task),
                                         names=getattr(a, "names", True))
        print(f"{window['app']}: {len(items)} elements, {log['rounds']} model round(s), "
              f"{t_read:.1f} s to read + {time.time() - t - t_read:.1f} s to choose")
    if tree["truncated"] or log["undrawable"]:
        print("Note: the window is very full, some elements were not considered.")
    if near is not None and (choice is None or confidence < a.warn_below):
        near += [(name, on_the_screen(i)) for name, i in
                 dialog.options(task, everything, log.get("ranked", []), *app_texts)]
    if choice is None:
        print("No element fits this task. Nothing was clicked.")
        return None
    node = choice["node"]
    print(f'Choice: "{label(node)}" ({node.get("role_description") or node["role"]}), confidence {confidence:.0%}'
          + ("  LOW: probably a guess" if confidence < a.warn_below else ""))
    return {**on_the_screen(choice), "confidence": confidence,
            "same_name": len(exact) > 1}        # equal names share the confidence, so it is low even when all fit


def menu_risky(task, item):
    return is_risky(task, {"name": " ".join(item["path"]), "description": item["english"]})


def on_screen(task):
    """"Click X" means something visible, so the window comes before the menus."""
    return bool(re.match(r"\W*(?:please\s+)?(?:click|tap|press)\b(?!.*\bmenu\b)", task, re.IGNORECASE))


def run_menu(item, window, task, dry_run):
    import menus
    print(f"Menu command: {menus.shown(item)}")
    if dry_run:
        print("Test mode: nothing was done.")
    elif confirm(menu_risky(task, item)):
        print(f"Done: {menus.press(window, item)}.")
    else:
        print("Nothing was done.")


def run_click(task, c, dry_run):
    """Frame an element, ask, and click it."""
    import mac_ui as ui
    with ui.Highlight(c["visible"]):
        ok = not dry_run and confirm(is_risky(task, c["node"]))
        if dry_run:
            print(f"Test mode: look at the red frame. It goes away in {FRAME_SECONDS} seconds.")
            time.sleep(FRAME_SECONDS)
    print(f"Done: {ui.click(c['window'], c['node'], c['full'], c['visible'], c.get('twice', False))}."
          if ok else "Nothing was clicked.")


def run_task(task, a, dm):
    """One typed task. Returns the question when nothing fits."""
    import mac_ui as ui
    import menus
    window = ui.pick_window(a.app)
    item = menus.usable(menus.find(task, window), window, not on_screen(task))
    if item and not on_screen(task):
        return run_menu(item, window, task, a.dry_run)
    near = []
    c = decide(task, a, dm, near=near)
    if item and (not c or c["confidence"] < a.warn_below):
        return run_menu(item, window, task, a.dry_run)
    if not c:
        question = dialog.ask(f"I did not find “{task[:60]}” in {window['app']}.", near)
        print(f"Skynet: {question['question']}")
        return question
    run_click(task, c, a.dry_run)


def prepare(task, a, dm):
    """The action for a spoken task, for hands_free.py."""
    import contextlib
    import actions
    import hands_free
    import mac_ui as ui
    import menus
    import open_app
    import web_search
    inside, task = web_search.split_app(task)
    if not task:
        return dialog.ask("I do not know that app. Say the command again with its full name.", retry=False)
    if inside and open_app.blocked(inside[1]):
        raise ui.UIError(f"{inside[0]} is on the never-act list.")
    front = next((w["bundle"] for w in ui.windows() if not ui.blocked(w["bundle"])), None)
    web = web_search.find(task, inside, front)
    if web:
        place = {web_search.WIKIPEDIA: "Wikipedia", web_search.SPOTIFY: "Spotify"}.get(web[2] if len(web) > 2 else None, "the web")
        return {"text": f"Search {place} for “{web[0][:40]}”", "sure": True, "frame": contextlib.nullcontext(),
                "act": lambda: web_search.search(*web)}
    if inside:
        a = argparse.Namespace(**{**vars(a), "app": inside[0]})
    app = open_app.find_app(task)
    if app:
        if open_app.blocked(app[1]):
            raise ui.UIError(f"{app[0]} is on the never-act list. Open it yourself.")

        def start():
            open_app.open_app(app)
            return f"opened {app[0]}"
        return {"text": f"Open {app[0]}", "sure": True, "frame": contextlib.nullcontext(), "act": start}
    place = actions.folder(task, front == "com.apple.finder" or bool(inside) and inside[1] == "com.apple.finder")
    if place:
        return {"text": f"Open the folder {place[0]}", "sure": True, "frame": contextlib.nullcontext(),
                "act": lambda: actions.open_folder(*place)}
    closing = actions.app_to_close(task)
    if closing:
        return {"text": f"Close {closing[0]}", "sure": True, "frame": contextlib.nullcontext(),
                "act": lambda: actions.close_app(closing)}
    window = ui.bring_forward(ui.pick_window(a.app))
    pages = actions.scroll_pages(task)
    if pages:
        return {"text": "Scroll " + ("up" if pages > 0 else "down"), "sure": True, "wait": 0.3,
                "frame": contextlib.nullcontext(), "act": lambda: actions.scroll(window, pages)}
    item = menus.usable(menus.find(task, window), window, not on_screen(task))
    c, near, menu_only = None, [], hands_free.menu_only(task)
    if not (item and not on_screen(task)) and not menu_only:
        c = decide(task, a, dm, forward=True, near=near)
    if item and (not c or c["confidence"] < hands_free.UNSURE):
        print(f"Menu command: {menus.shown(item)}")
        return {"text": f"Menu “{menus.shown(item)[:50]}”", "sure": not menu_risky(task, item),
                "frame": contextlib.nullcontext(), "act": lambda: menus.press(window, item)}

    def click(c, sure):
        return {"text": f"{'Play' if c.get('twice') else 'Click'} “{label(c['node'])[:40]}”", "sure": sure and not is_risky(task, c["node"]),
                "aloud": f"Click {dialog.aloud(c['node'])}",
                "frame": ui.Highlight(c["visible"]),
                "act": lambda: ui.click(c["window"], c["node"], c["full"], c["visible"], c.get("twice", False))}
    if menu_only and not item:
        return dialog.ask(f"{window['app']} has no menu command called “{task[:60]}”.", retry=False)
    if not c or c["confidence"] < hands_free.GUESS and not c.get("same_name"):
        problem = "I am not sure about" if c else "I did not find"
        return dialog.ask(f"{problem} “{task[:60]}” in {window['app']}.", [(name, click(n, True)) for name, n in near])
    return click(c, c["confidence"] >= hands_free.UNSURE)


def next_task(ask=input):
    """The next task as text, or None to quit."""
    return ask("\nWhat should I click? (Enter to quit) ").strip() or None


FRAME_SECONDS = 5                            # how long test mode shows its choice


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", nargs="?", help="one task; without it, tasks are asked one by one")
    p.add_argument("--app", help="app name, for example Safari")
    p.add_argument("--model", default=None, help="model folder or name (default: the trained model, see model_files.py)")
    p.add_argument("--max-side", type=int, default=1024, help="longest side of the image; trained at 1280, 1024 is faster")
    p.add_argument("--no-names", dest="names", action="store_false", help="do not give the model the names of the elements")
    p.add_argument("--warn-below", type=float, default=0.7)
    p.add_argument("--voice", action="store_true", help="hands-free: keep listening, act without asking unless risky")
    p.add_argument("--quiet", action="store_true", help="with --voice: only write the answers, do not say them")
    p.add_argument("--dry-run", action="store_true", help="highlight only, never click")
    a = p.parse_args()
    if not sys.stdin.isatty():
        sys.exit("ERROR: run this in a terminal. A person must confirm each click.")
    import mac_ui as ui
    import open_app
    import voice
    try:
        ui.check_permissions()
        if a.voice:
            voice.build()
    except (ui.UIError, voice.VoiceError) as e:
        sys.exit(f"ERROR: {e}")
    import model_files
    try:
        folder = a.model or model_files.ensure()
    except model_files.ModelError as e:
        sys.exit(f"ERROR: {e}")
    from mlx_model import DecisionModel, Guard
    Guard()
    dm = DecisionModel(folder)
    if a.voice:
        import hands_free
        hands_free.run(lambda task: prepare(task, a, dm), (ui.UIError, Skip), a.dry_run, a.quiet)
        return
    one, question = a.task, None
    while True:
        try:
            task = one or next_task()
            if not task:
                return
            app = open_app.find_app(task)
            kind, value = dialog.reply(task, question) if question else (None, None)
            question = None
            if kind == "option":
                run_click(task, value, a.dry_run)
            elif kind == "no":
                print("Nothing was clicked.")
            elif app:
                run_open(app, a.dry_run)
            else:
                question = run_task(task, a, dm)
        except (ui.UIError, Skip) as e:
            print(f"Stopped: {e}")
        except (KeyboardInterrupt, EOFError):
            print("\nStopped. Nothing else will be clicked.")
            return
        if one:
            return


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
