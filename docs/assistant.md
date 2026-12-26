# One-click assistant (macOS)

`assist.py` turns the model's letter into one real click. With typed tasks it frames the chosen element in red and **asks every time**. In [hands-free mode](#hands-free-voice) it acts alone unless it is unsure or the action looks risky, and stops as soon as you move the mouse.

## Set up

The simplest way is Skynet.app: only that app gets the permission, not the whole Terminal. [Install it](../README.md#install) or build it with `app/build.sh`.

It is a window around `assist.py`, with the same questions and the same rules. It works on the window right behind it and starts in voice and test mode: test mode never clicks. Choose **Typing** to write the tasks instead. After an update or a new build, press **Allow…** again for both permissions. A `--dev` build replaces `dist/Skynet.app`, so there is only one copy. With it, whoever can change the Python files in the project folder can use its permissions.

In **System Settings > Privacy & Security**, allow the app you run it from (for example Terminal) under **System & App Protection Override** and **Screen & System Audio Recording**. Then quit and reopen that app. On macOS 27.3 the first one is no longer under Accessibility, which only lists assistive apps: click **+**, add the app and choose **Override System Protections**. This permission lets everything started from that app control the Mac, so turn it off when you no longer need it.

## Use

```bash
source .venv/bin/activate
python assistant/assist.py --dry-run          # only highlights, never clicks
python assistant/assist.py                    # window behind the terminal
python assistant/assist.py --app Safari       # front window of one app
python assistant/assist.py --voice            # hands-free, in English
python assistant/assist.py --model FOLDER     # another model
```

Without `--model` it uses `decision_model_mlx/` if it is there, or downloads the trained model.

## Open an app

`open Safari`, `launch the Notes app` or `Hey, open Chrome` opens an installed app. With typed tasks it asks first; in hands-free mode it shows the name for 1.2 seconds. The name must be exactly the app's name, in English or in the Mac's language (`open_app.py`). No model is involved. Anything else, such as `open the Downloads folder`, is about the window behind.

Apps on the never-act list (terminals, password apps, System Settings, Claude) are not opened. Test mode only says which app it would open.

## Menu bar commands

Say or type the name of a menu command: `new folder`, `new tab`, `undo`, `zoom in`, `minimize`, `sort by name`. The model is not used, so there is no guess: the words must be exactly the name of one enabled item (`menus.py`).

- **English words work with menus in another language.** The English name comes from the app's own translations or macOS's. For apps without readable translations, such as Chrome, a few standard commands are found by their keyboard shortcut: tabs, windows, reload, back, copy, paste, undo, save, zoom.
- `click X` means something visible: the window comes first, and the menu is used only if nothing fits there or the model is below 70%.
- Risky words ask first here too, in English or Italian: quit, delete, trash, empty, send...
- If two items have the same name, it does nothing in the menus. Add the submenu's name, as in `sort by name`.
- The Apple menu (restart, shut down, log out) is never used.
- Single words work only for save, undo, redo, copy, paste, cut, print, refresh and minimize.

## Web searches and naming an app

By voice, `on Safari search the weather in Milan`, `search the weather in Milan in Chrome` or `google the weather in Milan` opens a Google results page (`web_search.py`). With a browser in front, `search ...` is enough. `search red fox on Wikipedia` opens the article, or Wikipedia's results. The words go to Google or Wikipedia, as when you type them there.

`search Christmas playlist on Spotify`, `search Spotify for jazz`, or `search ...` with Spotify in front opens the search inside Spotify. It shows the results and plays nothing.

`on Safari, new tab` or `in Finder, new folder` does the command in that app. Each phrase is still one step.

## Folders, scrolling and closing

By voice: `open Downloads` (also Documents, Desktop, Pictures, Movies, Applications and `open the Music folder`), `scroll down`, `scroll up a bit`, `scroll to the top`, `close Safari` (`actions.py`). Closing quits the app without asking, as its own Quit command does, so the app can still ask about unsaved work. For one window or tab say `close window` or `close tab`.

## How an element is chosen

1. If the task is exactly the name of one element, in English or in the Mac's language, that element is used, without the model.
2. If one name is clearly the closest, for example because a word was misheard, that element is used too, but never when the words differ in an opposite, such as mute and unmute or on and off. `play X` does this only with buttons that say play.
3. If no control has that name, plain text on the screen counts too, when only one matches exactly (`visible_text.py`). In Spotify and Music, `play Frosty the Snowman`, `play The Christmas Song by Olivia Dean` and `play the fourth song` double-click the title in the list.
4. Otherwise the model chooses, from the screenshot and a list with the role and name of each tagged element (`--no-names` leaves the list out). In hands-free mode it acts alone from 70% confidence, asks you to press **Confirm** from 50% to 70%, and below 50% it clicks nothing and [asks what you meant](#when-it-does-not-understand). On the test set 7 of 10 answers between 50% and 70% were right.
5. If several elements have the same name, the model chooses between them and it always asks when it is below 70%: they share the confidence, so even a good choice looks uncertain.

## When it does not understand

It asks, in writing and, in hands-free mode, also aloud: `I did not find “reports” in Finder. Did you mean 1 Downloads or 2 Documents?` (`dialog.py`).

- **The choices**, up to three, are the names in the window that look like your words, also when one was misheard, and the elements the model found most likely. On the 100 validation examples it would ask 19 times. In 9 of them the element was there, and the model's letters alone put it among the choices in 3. The names were not part of this test.
- **Answer** with the number, the name, or "no". Another name is tried once. A new command also works. The question stays open for 15 seconds after it was said.
- A risky choice still needs **Confirm**.
- "Again" repeats the last command. "Skynet, what can you do?" gets a short answer, and so does a request it does not know, such as "can you sing". Other talk gets none.
- The microphone is off while Skynet talks, so that it does not hear itself: to stop it then, move the mouse or press the button. The voice is the Mac's own, offline. It never reads what is written in a field. Turn it off with **Spoken questions** or `--quiet`.

The sentences are fixed: the model is trained to answer only with a letter. Adding the app's name or the previous request to its prompt did not help: 82 of 100 validation answers were right with and without them.

## Hands-free (voice)

With `--voice`, or **Voice** in Skynet (the default), it keeps listening in English. Each phrase starts after a short pause. A panel above the Dock, inspired by [Skyfall](https://github.com/PycKamil/skyfall), is small while it listens and grows to show your words and what it is about to do. It has a Pause or **Stop** button and an **✕** that turns everything off. Drag it where you like. It disappears with Skynet.

- **It acts without asking** when the model is at least 70% sure. It first shows the action for 1.2 seconds. On the test set about 1 in 6 of these answers was wrong, so watch the panel and the red frame.
- **It asks first when it is not sure** (50% to 70%) **or for risky words**, such as delete, send or buy, in the task or in the button's name: press **Confirm** on the panel. Without it nothing happens after 8 seconds. A spoken "yes" does not count. A risky button with a harmless name is not recognized.
- **Move the mouse to take over**, press **Stop**, or say "stop". The action is dropped and the microphone goes off. Press **Resume** to go on, then let go of the mouse.
- Only phrases that start with a command verb count ("open", "click", "search"...). Other talk is ignored, but a video or another person can still say something that sounds like a command.
- It works in any app that exposes its buttons, one window at a time: the front one, not counting never-act apps such as Claude. If something covers that window, it brings it forward first. The Dock is not included yet.
- Speech uses Apple's on-device models through `listen.swift` and downloads nothing: English must be installed in **System Settings > Keyboard > Dictation**. No audio is saved.

In test mode it only shows what it would do.

## What happens

1. Reads the window's buttons and fields through Accessibility, and takes a screenshot of that window only.
2. Draws letter tags like those used in training. With more than 24 elements, it runs several rounds and then a final between the winners.
3. Shows the choice and its confidence, and frames the element. "No element fits" is a valid result.
4. After you confirm, or on its own in hands-free mode, it checks that the element has not moved or changed, then presses it.

## Safety

- `y` confirms a normal click. Tasks or buttons with words such as delete, send, buy or allow need the whole word `yes`. This word list is only a help: it cannot recognize every risky button.
- It refuses to act in terminals, password managers, System Settings and Claude. It skips password fields.
- It needs a real terminal, so a script cannot simply pipe in the answer.
- Screenshots stay on the Mac and are deleted right after use.

## Limits

- One left click per task, or a double click to play a song. It does not type, scroll, drag or plan several steps.
- Some apps expose few or no elements. Apps built on Chromium, such as Spotify and Slack, describe their controls only on request: Skynet asks the first time it reads them, which can take about 3 seconds more. They keep doing it until you quit them, and may use a little more memory. Not every app answers.
- Confidence is not a guarantee: the base model was right in only 70% of the cases where it was at least 90% confident.
