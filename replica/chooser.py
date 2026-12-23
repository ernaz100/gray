"""Who says the sentence at each new plan of a walk in Replica (walk.py --sentences ...).

steerv1 follows a handful of sentences (prompt_score.py: left and right in 153 and 167 of 216 walks, "stops" in 185, "turns
around" in a third). A chooser is asked every ``--sentence-every`` frames, when a new plan is made, and answers with one of
them; the model then plans from the 2 s just walked and that sentence. The five sentences, in the wording of the sentence
tests (runs/prompts/<kind>/starts.npz), X being the object's phrase:

    towards   C walks towards the X.
    left      C turns to the left.
    right     C turns to the right.
    around    C turns around and walks towards the X.
    stop      C walks towards the X and stops in front of it.

A chooser is called with one dict, the "look":

    object, phrase   the object's class in the scan and how the sentence names it
    picture          what the camera shows now (H, W, 3), u8
    seconds, frame   walked so far
    history          the earlier choices of this walk (dicts with frame, seconds, kind, sentence)
    pose, scene      the head pose (9, the track's frame) and the scene's maps: for the oracle only, an agent does not get them
    log              the walk's folder (requests are written there)

and returns {"kind": one of the five, ...what it wants logged}.

    oracle        no model and not an agent: it reads the map and the object's place, which only the test knows. The ceiling of
                  what any chooser can get out of these five sentences with this motion model. Rule, at every choice:
                    1. the head is within 0.8 m of the object's box, seen from above: stop (the test counts the pelvis within 1 m,
                       and the head is a little ahead of it)
                    2. else take the point 1.5 m along the shortest walkable way to the object (the walking-distance field of
                       loop.Scene; from off the floor, from the nearest floor cell); nearer than 0.3 m: the object itself
                    3. its bearing from where the camera looks, seen from above, left positive:
                       within 30 degrees: towards; up to 135 degrees to a side: left or right; beyond: around
    oracle-once   the same, but "around" is said at most once in a walk; afterwards left or right, by the side
    oracle-sides  the same, never "around": left or right, by the side
    waypoint      not a sentence but a point to be at (for steerv3, gray/steer.py --head-levels frames): the same map and object, the
                  answer is where the head should be in 1 to 2 s, by how far it is and how much it has to turn, and which way it should look. The point lies on the same
                  shortest way, at most 1.4 m ahead (less when the way is to the side or behind: turning takes time), and never
                  round a corner: the straight line to it keeps 0.2 m from anything blocked. Only the place and the direction are chosen;
                  height and tilt are always those of an ordinary upright person. The sentence stays "walks towards"; within
                  0.8 m of the object it is "stops", and the point is where the head is, looking at the object.
    astra         a vision-language model behind an HTTP API, given the task, the view and its earlier choices (no map). The
                  request is built and written to the walk's folder; it is sent only with --allow-api and a key in the
                  environment. Without those it is a dry run that answers "towards" (the walk is then the fixed one).
                  Assumed, not confirmed: OpenAI's "gpt-6.3-astra" behind the chat-completions format with a picture as a
                  data URL. Model, address and the key's variable are parameters.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

SENTENCES = {"towards": "C walks towards the {x}.", "left": "C turns to the left.", "right": "C turns to the right.",
             "around": "C turns around and walks towards the {x}.", "stop": "C walks towards the {x} and stops in front of it."}
RATE, SOON, IN = 15, 15, 30  # frames from a plan to its waypoint: 1 s (the next plan) to 2 s
PACE, TURNING, CLEAR = 0.9, 150.0, 0.2  # what sets them: metres a second, degrees a second; metres the straight line to a waypoint keeps from anything blocked
FAR, SLOWER, LEAST = 1.4, 1.0, 0.3  # metres to a waypoint straight ahead, what a way straight behind takes off that, and the least
THERE, AHEAD, STRAIGHT, BEHIND = 0.8, 1.5, 30.0, 135.0  # metres from the head to the object at which it says stop; metres looked ahead along the way; degrees


def sentence(kind: str, phrase: str) -> str:
    return SENTENCES[kind].format(x=phrase)


def looking(pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A head pose (9) -> the camera's forward and left axes seen from above, in the scan's (x, y) (loop.camera_of: x down, y left, z forward)."""
    first, second = pose[3:6] / np.linalg.norm(pose[3:6]), pose[6:9]
    second = second - first * (first @ second)
    second = second / np.linalg.norm(second)
    third = np.cross(first, second)
    forward, left = np.array([first[2], -third[2]]), np.array([first[1], -third[1]])  # the scan's (x, y) is the track's (X, -Z)
    return forward / max(np.linalg.norm(forward), 1e-9), left / max(np.linalg.norm(left), 1e-9)


def bearing(pose: np.ndarray, towards: np.ndarray) -> float:
    """Degrees from where the camera looks to a direction (2, the scan's x and y), seen from above; left is positive."""
    forward, left = looking(pose)
    return math.degrees(math.atan2(float(towards @ left), float(towards @ forward)))


class Oracle:
    """Reads the map and the object's place: not an agent, the ceiling for one (the module's text has the rule)."""

    def __init__(self, around: str = "always") -> None:
        assert around in ("always", "once", "never")
        self.around, self.fields = around, {}

    def way(self, scene, kind: str, xy: np.ndarray) -> tuple[np.ndarray, float]:
        """The point ``AHEAD`` metres along the shortest walkable way from ``xy`` to the object, and the walking distance from here."""
        key = (scene.name, kind)
        if key not in self.fields:
            far = scene.walking_distance(scene.near(kind))
            rows, cols = ndimage.distance_transform_edt(~np.isfinite(far), return_indices=True)[1]  # per cell, the nearest cell with a way
            self.fields[key] = (far, rows, cols)
        far, rows, cols = self.fields[key]
        row, col = scene.cell_of(xy)
        row, col = int(np.clip(row, 0, far.shape[0] - 1)), int(np.clip(col, 0, far.shape[1] - 1))
        row, col = int(rows[row, col]), int(cols[row, col])
        whole, gone = float(far[row, col]), 0.0
        while gone < AHEAD and far[row, col] > 0:
            best = None
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = row + dr, col + dc
                    if (dr or dc) and 0 <= rr < far.shape[0] and 0 <= cc < far.shape[1] and np.isfinite(far[rr, cc]):
                        cost = math.hypot(dr, dc) * scene.cell
                        if best is None or far[rr, cc] + cost < best[0]:
                            best = (far[rr, cc] + cost, rr, cc, cost)
            if best is None or far[best[1], best[2]] >= far[row, col]:
                break  # no neighbour is nearer: stay
            row, col, gone = best[1], best[2], gone + best[3]
        return scene.origin + (np.array([col, row]) + 0.5) * scene.cell, whole

    def __call__(self, look: dict) -> dict:
        scene, kind, pose = look["scene"], look["object"], look["pose"]
        xy = np.array([pose[0], -pose[2]])
        gap = float(scene.to_object(xy, kind))
        point, walk = self.way(scene, kind, xy)
        towards = point - xy
        aim = "the way"
        if np.linalg.norm(towards) < 0.3:  # at the end of the way: the nearest object of the class itself
            which = scene.names == kind
            angles = 2 * np.arctan2(scene.turns[which][:, 2], scene.turns[which][:, 3])
            boxes = [np.array([math.cos(a) * c[0] - math.sin(a) * c[1], math.sin(a) * c[0] + math.cos(a) * c[1]]) for c, a in zip(scene.centres[which], angles)]
            towards, aim = min((b - xy for b in boxes), key=np.linalg.norm), "the object"
        angle = bearing(pose, towards)
        said_around = any(choice["kind"] == "around" for choice in look["history"])
        if gap <= THERE:
            kind_said = "stop"
        elif abs(angle) <= STRAIGHT:
            kind_said = "towards"
        elif abs(angle) > BEHIND and (self.around == "always" or (self.around == "once" and not said_around)):
            kind_said = "around"
        else:
            kind_said = "left" if angle > 0 else "right"
        return {"kind": kind_said, "bearing_deg": round(angle, 1), "to_object_m": round(gap, 2), "walking_m": round(walk, 2) if np.isfinite(walk) else None, "aimed_at": aim}


class Waypoint(Oracle):
    """Reads the map and the object's place, and answers with a head pose to be at in ``SOON`` to ``IN`` frames (the module's text has the rule)."""

    def __init__(self) -> None:
        super().__init__()
        from scene import upright_starts

        real = upright_starts()  # poses of upright people, each in its own frame
        self.height, self.six = float(np.median(real[:, 1])), real[:, 3:].mean(0)

    def field(self, scene, kind: str) -> np.ndarray:
        """Walking distance to the floor nearest to an object of the class: within 0.6 m of it, or as near as the floor gets (up to 1 m)."""
        key = (scene.name, kind)
        if key not in self.fields:
            rows, cols = np.indices(scene.main.shape)
            centres = scene.origin + (np.stack([cols, rows], axis=-1) + 0.5) * scene.cell
            gap = np.where(scene.main & scene.beside(kind), scene.to_object(centres, kind), np.inf)  # on the object's side of the wall
            if not np.isfinite(gap).any():  # no such place on this floor: as near as it gets
                gap = np.where(scene.main, scene.to_object(centres, kind), np.inf)
            labels, count = ndimage.label(gap <= 1.0, structure=np.ones((3, 3)))  # one patch of floor per object, roughly
            nearest = ndimage.minimum(gap, labels, index=np.arange(count + 1))
            far = scene.walking_distance((labels > 0) & (gap <= np.maximum(0.6, nearest[labels] + 0.05)))
            self.fields[key] = (far, *ndimage.distance_transform_edt(~np.isfinite(far), return_indices=True)[1])
        return self.fields[key]

    def route(self, scene, kind: str, xy: np.ndarray) -> np.ndarray:
        """The shortest walkable way from ``xy`` to the object, cell by cell (N, 2)."""
        far, rows, cols = self.field(scene, kind)
        row, col = scene.cell_of(xy)
        row, col = int(np.clip(row, 0, far.shape[0] - 1)), int(np.clip(col, 0, far.shape[1] - 1))
        row, col = int(rows[row, col]), int(cols[row, col])
        way = [(col, row)]
        while far[row, col] > 0:
            near = [(far[row + dr, col + dc] + math.hypot(dr, dc) * scene.cell, row + dr, col + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                    if (dr or dc) and 0 <= row + dr < far.shape[0] and 0 <= col + dc < far.shape[1] and far[row + dr, col + dc] < far[row, col]]
            if not near:
                break
            _, row, col = min(near)
            way.append((col, row))
        return scene.origin + (np.array(way) + 0.5) * scene.cell

    def __call__(self, look: dict) -> dict:
        scene, kind, pose = look["scene"], look["object"], look["pose"]
        xy = np.array([pose[0], -pose[2]])
        gap, way = float(scene.to_object(xy, kind)), self.route(scene, kind, xy)
        which = scene.names == kind
        angles = 2 * np.arctan2(scene.turns[which][:, 2], scene.turns[which][:, 3])
        things = np.array([[math.cos(a) * c[0] - math.sin(a) * c[1], math.sin(a) * c[0] + math.cos(a) * c[1]] for c, a in zip(scene.centres[which], angles)])
        thing = things[np.linalg.norm(things - way[-1], axis=1).argmin()]
        gone = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))])
        there = gap <= THERE and scene.at(scene.beside(kind), xy)
        if there:
            point, towards = xy, thing - xy
        else:
            soon = way[min(int(np.searchsorted(gone, 0.6)), len(way) - 1)] - xy  # which way it sets off
            angle = bearing(pose, soon if np.linalg.norm(soon) > 0.2 else thing - xy)
            reach = max(FAR - SLOWER * abs(angle) / 180, LEAST)
            at, clear = 0, scene.walkable | (scene.inside & (scene.clear >= CLEAR))
            for k in range(len(way)):  # as far along the way as it can be reached in a straight line
                if gone[k] > reach:
                    break
                line = way[0] + np.linspace(0, 1, 2 + int(np.linalg.norm(way[k] - way[0]) / scene.cell))[:, None] * (way[k] - way[0])
                if gone[k] > LEAST and not all(scene.at(clear, q) for q in line):
                    break
                at = k
            point = way[at]
            on = way[min(int(np.searchsorted(gone, gone[at] + 0.5)), len(way) - 1)]  # looking along the way from there, at its end at the object
            towards = on - point if np.linalg.norm(on - point) > 0.25 else thing - point
        turn = abs(bearing(pose, towards))
        when = int(np.clip(RATE * (np.linalg.norm(point - xy) / PACE + turn / TURNING), SOON, IN))
        yaw = math.atan2(-towards[0], -towards[1])  # the track's frame: a heading psi points along (-sin psi, cos psi) in (x, z), and z is the scan's -y
        return {"kind": "stop" if there else "towards", "waypoint": [round(float(v), 3) for v in point], "yaw": round(yaw, 4), "in": when,
                "way": way[::3].round(2).tolist() + [way[-1].round(2).tolist()], "to_object_m": round(gap, 2), "walking_m": round(float(gone[-1]), 2)}

    def pose(self, choice: dict) -> np.ndarray:
        """The waypoint as a head pose (9) in the track's ground frame, with the ordinary height and tilt."""
        from scene import place

        first = self.six[:3] / np.linalg.norm(self.six[:3])
        second = self.six[3:] - first * (first @ self.six[3:])
        own = np.concatenate([[0.0, self.height, 0.0], first, second / np.linalg.norm(second)])
        from scene import heading

        return place(own[None], choice["yaw"] - heading(own), choice["waypoint"][0], -choice["waypoint"][1])[0]


SYSTEM = ("You guide a person who wears a head camera through a home. About every {every:g} seconds you are shown what the camera sees "
          "and you choose what the person does next. The person can only follow one of these sentences:\n{options}\n"
          "Answer with exactly one of these sentences and nothing else.")
TASK = "Task: walk to the {x} and stop in front of it. {seconds:g} s have passed.\n{history}\nThis is the view now. What does the person do next?"


class Astra:
    """A vision-language model behind an HTTP API as the chooser. Sends only with ``allow`` and a key in the environment."""

    def __init__(self, model: str = "gpt-6.3-astra", url: str = "https://api.openai.com/v1/chat/completions", key_env: str = "OPENAI_API_KEY",
                 allow: bool = False, every_s: float = 2.0, side: int = 512, timeout: float = 120.0) -> None:
        self.model, self.url, self.key_env, self.every_s, self.side, self.timeout = model, url, key_env, every_s, side, timeout
        self.key = os.environ.get(key_env) if allow else None
        if allow and not self.key:
            raise SystemExit(f"--allow-api without a key in ${key_env}: nothing is sent")
        self.sent = 0

    def request(self, look: dict) -> dict:
        """The whole request body for one choice."""
        options = "\n".join(f"- {sentence(kind, look['phrase'])}" for kind in SENTENCES)
        history = "\n".join(f"At {c['seconds']:g} s you chose: {c['sentence']}" for c in look["history"]) or "This is the first choice."
        picture = Image.fromarray(look["picture"]).resize((self.side, self.side), Image.LANCZOS)
        buffer = io.BytesIO()
        picture.save(buffer, format="JPEG", quality=85)
        image = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
        return {"model": self.model,
                "messages": [{"role": "system", "content": SYSTEM.format(every=self.every_s, options=options)},
                             {"role": "user", "content": [{"type": "text", "text": TASK.format(x=look["phrase"], seconds=look["seconds"], history=history)},
                                                          {"type": "image_url", "image_url": {"url": image}}]}]}

    @staticmethod
    def parse(answer: str) -> str | None:
        """The model's text -> one of the five kinds, or None when it names none (or several)."""
        text = " ".join(answer.lower().split())
        found = {kind for kind, words in (("around", ("turns around", "turn around")), ("left", ("to the left", "turns left", "turn left")),
                                          ("right", ("to the right", "turns right", "turn right")), ("stop", ("stops", "stop in front", "stop."))) if any(w in text for w in words)}
        if not found and "towards" in text:
            found = {"towards"}
        return found.pop() if len(found) == 1 else None

    def __call__(self, look: dict) -> dict:
        body = self.request(look)
        folder = Path(look["log"])
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"request_{look['frame']:03d}.json").write_text(json.dumps(body))
        if not self.key:  # a dry run: the request is on disk, nothing leaves the machine
            return {"kind": "towards", "dry_run": True}
        call = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(call, timeout=self.timeout) as reply:
            answer = json.loads(reply.read())
        self.sent += 1
        (folder / f"answer_{look['frame']:03d}.json").write_text(json.dumps(answer))
        text = answer["choices"][0]["message"]["content"]
        kind = self.parse(text if isinstance(text, str) else " ".join(part.get("text", "") for part in text))
        return {"kind": kind or "towards", "answer": text, "understood": kind is not None, "tokens": answer.get("usage")}


def make(args):
    """The chooser walk.py asked for (``--sentences``)."""
    if args.sentences.startswith("oracle"):
        return Oracle({"oracle": "always", "oracle-once": "once", "oracle-sides": "never"}[args.sentences])
    if args.sentences == "waypoint":
        return Waypoint()
    if args.sentences == "astra":
        return Astra(args.api_model, args.api_url, args.api_key_env, args.allow_api, args.sentence_every / 15)
    raise SystemExit(f"no chooser called {args.sentences}")
