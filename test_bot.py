"""Tests of the fishing loop against a small simulated game (no Icarus needed)."""

import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

import bot
import vision
from vision import Minigame


class FakeGame:
    """Plays the role of the game: reacts to the mouse, provides what vision would read."""

    def __init__(self, bite_after=5.0, castable=True, marker_visible=True, direction=1):
        self.direction = direction
        self.held = set()
        self.reeling = False  # what the game believes about the button
        self.confirm = False
        self.blocked_until = 0.0
        self.now = 0.0
        self.line = "in"
        self.changed = 0.0
        self.press = None
        self.zone, self.speed, self.progress = 0.4, 0.0, 0.4
        self.bite_after, self.castable, self.marker_visible = bite_after, castable, marker_visible

    def set(self, button, down):
        if down == (button in self.held):
            return
        (self.held.add if down else self.held.discard)(button)
        if button == "left" and self.line == "fight" and self.now - self.changed > 0.25:
            self.reeling = down
        if button == "right" and down:
            self.move("in")
        elif button == "left" and down:
            self.press = self.now
            if self.line == "out" and self.hook() == "bite":
                self.zone, self.speed, self.progress = 0.4, 0.0, 0.4
                self.reeling = True  # a release before the panel opens is missed
                self.move("fight")
        elif button == "left" and self.line == "in":
            if self.confirm:  # the first click only puts the caught fish away
                self.confirm = self.now - self.changed < 1.8
            elif self.now < self.blocked_until:
                pass
            elif self.now - self.press < 0.9:  # a short click is a failed throw
                self.blocked_until = self.now + 2.0
            elif self.castable:
                self.move("out")

    def move(self, line):
        self.line, self.changed = line, self.now

    def fish(self):
        phase = (self.now - self.changed) % 6
        return 0.35 + self.direction * 0.25 * min(phase, 6 - phase) / 3

    def tick(self, dt=1 / 30):
        self.now += dt
        if self.line != "fight":
            return
        self.speed = min(0.18, self.speed + 3 * dt) if self.reeling else max(-0.4, self.speed - 3 * dt)
        self.zone = min(0.9, max(0.1, self.zone + self.speed * dt))
        self.progress += (0.1 if abs(self.fish() - self.zone) < 0.095 else -0.064) * dt
        if self.progress >= 1 or self.progress <= 0:
            self.confirm = self.progress >= 1
            self.move("in")

    def hook(self, _=None):
        if self.line != "out" or self.now - self.changed < 1:
            return None
        waited = (self.now - self.changed) % (self.bite_after + 5)  # bites repeat if missed
        if self.bite_after < waited < self.bite_after + 1.5:
            return "bite"
        return "waiting" if self.marker_visible else None

    def minigame(self, _=None):
        if self.line != "fight" or self.now - self.changed < 0.2:
            return None
        return Minigame(self.zone - 0.095, self.zone + 0.095, self.fish(), min(1, self.progress))


class FishingLoop(unittest.TestCase):
    def play(self, game, seconds, during=None):
        fisher = bot.Fisher(game, log=lambda _: None)
        with mock.patch.multiple(
            bot, find_hook=game.hook, read_minigame=game.minigame
        ):
            while game.now < seconds:
                game.tick()
                if during:
                    during(game)
                fisher.step(game.now, None)
        return fisher

    def test_catches_fish_again_and_again(self):
        fisher = self.play(FakeGame(), 120)
        self.assertGreaterEqual(fisher.caught, 5)
        self.assertEqual(fisher.lost, 0)

    def test_catches_fish_that_swim_left_first(self):
        fisher = self.play(FakeGame(direction=-1), 120)
        self.assertGreaterEqual(fisher.caught, 5)
        self.assertEqual(fisher.lost, 0)

    def test_confirms_the_catch_without_a_failed_cast(self):
        messages = []
        game = FakeGame()
        with mock.patch.object(bot.Fisher, "_cast_failed", lambda *a: messages.append(a)):
            self.play(game, 60)
        self.assertEqual(messages, [])

    def test_works_when_only_the_yellow_marker_is_visible(self):
        self.assertGreaterEqual(self.play(FakeGame(bite_after=20, marker_visible=False), 120).caught, 2)

    def test_waits_for_the_bite_when_the_marker_disappears(self):
        def lose_sight(game):
            game.marker_visible = game.now - game.changed < 6

        fisher = self.play(FakeGame(bite_after=25), 120, during=lose_sight)
        self.assertGreaterEqual(fisher.caught, 2)
        self.assertEqual(fisher.failed_casts, 0)

    def test_stops_when_casting_never_works(self):
        game = FakeGame(castable=False)
        fisher = bot.Fisher(game, log=lambda _: None)
        with mock.patch.multiple(
            bot, find_hook=game.hook, read_minigame=game.minigame
        ), self.assertRaises(bot.StopFishing):
            while game.now < 200:
                game.tick()
                fisher.step(game.now, None)


class PauseAndResume(unittest.TestCase):
    def test_pauses_without_clicking_and_continues(self):
        for switch_at in (4, 7.5, 9, 14, 15.5):  # waiting, biting, reeling, after the catch
            with self.subTest(switch_at=switch_at):
                game = FakeGame()
                game.finish = lambda game=game: [game.set(b, False) for b in list(game.held)]
                game.keep_active = lambda: True
                session = bot.Session(game)
                beeps, held_in_pause = [], set()
                with mock.patch.multiple(
                    bot,
                    find_hook=game.hook,
                    read_minigame=game.minigame,
                    rod_score=lambda _: 1.0,
                    beep=beeps.append,
                    log=lambda _: None,
                    save_trace=lambda _: None,
                    save_debug_image=lambda _: None,
                ):
                    session.update(0, "image", True, True)
                    while game.now < 90:
                        game.tick()
                        away = switch_at < game.now < switch_at + 12
                        image = None if away else "image"  # minimized: no images
                        session.update(game.now, image, not away, False)
                        if away and game.now > switch_at + bot.FRAME_TIMEOUT + 0.1:
                            held_in_pause |= game.held
                    self.assertEqual(held_in_pause, set())
                    self.assertEqual(beeps, [1])
                    self.assertGreaterEqual(session.fisher.caught, 2)
                    session.update(game.now, None, False, True)
                    self.assertIsNone(session.fisher)  # F8 also ends a pause

    def run_with_menu(self, menu_from, menu_until, end):
        game = FakeGame()
        game.finish = lambda: [game.set(b, False) for b in list(game.held)]
        game.keep_active = lambda: True
        session, beeps, held = bot.Session(game), [], set()
        in_menu = lambda _: float(not menu_from < game.now < menu_until)
        with mock.patch.multiple(
            bot,
            find_hook=game.hook,
            read_minigame=game.minigame,
            rod_score=in_menu,
            beep=beeps.append,
            log=lambda _: None,
            save_trace=lambda _: None,
            save_debug_image=lambda _: None,
        ):
            session.update(0, "image", True, True)
            while game.now < end:
                game.tick()
                session.update(game.now, "image", True, False)
                if menu_from < game.now < menu_until:
                    held |= game.held
        return session, beeps, held

    def test_never_clicks_into_a_menu(self):
        for opened in (1, 4, 7.5, 9, 14, 15.5):
            with self.subTest(opened=opened):
                session, beeps, held = self.run_with_menu(opened, opened + 20, 90)
                self.assertEqual(held, set())
                self.assertEqual(beeps, [1])
                self.assertGreaterEqual(session.fisher.caught, 1)

    def test_ends_when_the_rod_stays_away(self):
        session, beeps, _ = self.run_with_menu(5, 200, 90)
        self.assertIsNone(session.fisher)
        self.assertEqual(beeps, [1, 2])

    def test_does_not_start_in_a_menu(self):
        session, beeps, held = self.run_with_menu(-1, 200, 5)
        self.assertIsNone(session.fisher)
        self.assertEqual((beeps, held), ([2], set()))


class RunLoop(unittest.TestCase):
    def run_with(self, keys, foreground=True):
        """Play back F8 states; the game window closes when they run out."""
        keys = iter([False, *keys])
        state = {"open": True, "frames": 0, "toggles": []}

        def f8_down():
            try:
                return next(keys)
            except StopIteration:
                state["open"] = False
                return False

        class Capture:
            hwnd = 1

            def __init__(self, hwnd=None):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def is_foreground(self):
                return foreground

            def next_frame(self, after=-1, timeout=0):
                if not state["open"]:
                    raise bot.CaptureError("closed")
                state["frames"] += 1
                return mock.Mock(time=float(state["frames"]), image="image")

        class Session:
            def __init__(self, *_):
                self.fisher = None

            def update(self, now, image, foreground, toggled):
                if toggled:
                    self.fisher = None if self.fisher else "fishing"
                    state["toggles"].append(bool(self.fisher))

        with mock.patch.multiple(
            bot, f8_down=f8_down, window_exists=lambda _: state["open"], WindowCapture=Capture,
            Session=Session, Mouse=mock.Mock(), log=lambda _: None, IDLE_POLL=0,
        ):
            bot.run()
        return state["toggles"], state["frames"]

    def test_takes_no_images_while_idle(self):
        self.assertEqual(self.run_with([False] * 20), ([], 0))

    def test_f8_starts_and_stops_once_per_press(self):
        toggles, _ = self.run_with([True, True, True, False, False, True, True, False])
        self.assertEqual(toggles, [True, False])

    def test_f8_in_another_window_does_not_start(self):
        self.assertEqual(self.run_with([True, False], foreground=False), ([], 0))


class Vision(unittest.TestCase):
    """Cut-outs of real game images, pasted into an otherwise empty screen."""

    def screen(self, name, left, top, height=1440):
        cutout = cv2.imread(str(Path(__file__).parent / "test_images" / f"{name}.png"))
        image = np.zeros((1440, 2560, 3), np.uint8)
        image[top : top + cutout.shape[0], left : left + cutout.shape[1]] = cutout
        return cv2.resize(image, (height * 16 // 9, height), interpolation=cv2.INTER_AREA)

    def test_reads_the_hook_marker(self):
        expected = {"night_waiting": "waiting", "night_bite": "bite", "dusk_waiting": "waiting",
                    "low_waiting": "waiting", "low_bite": "bite", "low_water": None, "snow_bite": "bite"}
        for name, kind in expected.items():
            for height in (1440, 1080):
                with self.subTest(name=name, height=height):
                    self.assertEqual(vision.find_hook(self.screen(name, 1180, 800, height)), kind)

    def test_sees_the_rod_in_front_of_any_scenery(self):
        for name, rod in {"night_rod": True, "low_rod": True, "night_other_tool": False}.items():
            for height in (1440, 1080):
                with self.subTest(name=name, height=height):
                    score = vision.rod_score(self.screen(name, 2440, 980, height))
                    self.assertEqual(score > vision.ROD_THRESHOLD, rod)


if __name__ == "__main__":
    unittest.main()
