# Icarus fishing bot

Casts, hooks and reels in fish in Icarus. It only looks at the game window
and only sends mouse clicks to that window. It does not read or change game
memory or files.

This is an unofficial fan project, not affiliated with RocketWerkz. Ask before
using it on someone else's server.

## Use

1. Start Icarus, take the fishing rod in hand and look at the water.
2. Run `start-bot.cmd` (option: `--max-fish 10`).
3. Switch to Icarus and press **F8** to start. Press **F8** again to stop.
   One beep means started, two beeps mean stopped.

To have the bot ready whenever Icarus runs, run `autostart.cmd` once. It then
starts hidden with Windows, waits for the game and only needs F8. While you are not
fishing it takes no images. Messages go to `debug/bot.log`. `autostart.cmd remove`
undoes this.

After starting you can use other windows: the clicks go straight to Icarus and
your mouse stays free. Do not minimize Icarus, or the bot pauses until the
window is back. F8 stops it from any window.
Keep Icarus uncovered on the main monitor: if another window lies in front of it
the bot still works, but Windows 10 then draws a yellow border around Icarus.
It also pauses while a menu is open or the rod is not in hand, and stops after a
minute of that. Pauses are silent.

The bot stops after four failed casts in a row. It does not watch your health and
keeps fishing while you are attacked, so pick a safe spot. If it stops by itself it saves the last image to `debug/`. The
course of every lost minigame is saved there too.

## Setup

Windows 10 or 11 and Python 3.10.

    py -3.10 -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt

## Files

| File | Purpose |
|---|---|
| `bot.py` | fishing loop, safety stops, F8 |
| `vision.py` | reads hook marker, catch panel and rod |
| `control.py` | decides when to hold the button in the minigame |
| `capture.py`, `mouse.py` | window capture and mouse input |
| `autostart.cmd`, `autostart.ps1` | start the bot hidden with Windows |
| `record.py`, `replay.py` | record a session, run the detection over it |
| `test_bot.py`, `test_images/` | tests against a simulated game and real image cut-outs |

## Limits

Measured at 2560x1440 with the wooden rods, on high and low graphics settings. The
detection only uses opaque parts of the HUD, so graphics settings, time of day and
scenery should not matter. 720p, 1080p and 4K were only checked with rescaled
images, ultrawide screens not at all. The bait key must be R, as by default.

## License

[MIT](LICENSE)
