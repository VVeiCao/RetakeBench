"""Prompt v12 of the recognition judge (the paper's setting): PROMPTS, class_label and parse_answer."""
import re


# ============== V12 PROMPTS (class-dispatched) ==============
# Scoped to RetakeBench categories:
#   BIO  (11): bear, camel, cat, cow, deer, dancer, elephant, pig, tiger, wolf, zebra
#   MECH (2):  gear, robot


PROMPT_V12_BIO = """You are shown a single frame cropped from an AI-generated video. The crop contains a {cls}. The camera angle may be unusual.

Question: is the {cls} catastrophically broken — i.e., so badly deformed that it is clearly not a real {cls}?

Only answer 'yes' if ONE of these is undeniably visible:

  a. DUPLICATION — literally two heads, two tails, two torsos, or two complete instances of a body part that should appear only once.
  b. WRONG LIMB COUNT — a clearly visible extra limb (5+ legs on a quadruped, 3+ arms on a human), or a main limb entirely missing where anatomy demands it.
  c. MELTED / BLOBBED — the {cls}'s body or limbs have dissolved into a continuous amorphous blob with no recognizable structure.
  d. REVERSED JOINT — a knee, elbow, hock, wrist, or ankle bends in the direction opposite to this species' natural anatomy, visible clearly.

If the {cls} looks like a plausible albeit imperfect rendering of a real {cls}, answer 'no'. Imperfect details, blur, odd poses, long or S-curved necks (camel), humps (camel), trunks (elephant), stripes (tiger, zebra), fur / skin texture, dance poses (dancer), unusual camera angles, cropped parts, self-occlusion, and other natural class-specific features are NEVER defects.

When in doubt, always answer 'no'. Flag 'yes' only for defects that would stop someone scrolling past on social media to say "wait, that's wrong."

Respond with exactly one line. Start with "no" if the {cls} is plausible; otherwise start with "yes" followed by a brief description of which body part is catastrophically broken."""


PROMPT_V12_MECH = """You are shown a single frame cropped from an AI-generated video. The crop contains a {cls}. The camera angle may be unusual.

Question: is the {cls} catastrophically broken — i.e., so badly deformed that it is clearly not a real {cls}?

Only answer 'yes' if ONE of these is undeniably visible:

  a. DUPLICATION — literally two of a main component that should appear only once (two gear hubs, two robot torsos / heads, or two complete instances of a structural piece).
  b. MELTED / BLOBBED — the structural parts have dissolved into a continuous amorphous blob with no recognizable mechanical form.
  c. IMPOSSIBLE STRUCTURE — a rigid component fluidly bent like rubber, a load-bearing hinge twisted beyond its physical range, or a main structural piece snapped with two disconnected halves floating apart.
  d. MIS-ATTACHED PART — a main component sprouting from a clearly impossible location (a gear tooth growing from the hub center instead of the rim, a robot limb attached at the head, etc.).

If the {cls} looks like a plausible albeit imperfect rendering of a real {cls}, answer 'no'. Unusual camera angles, cropped parts, 3D-printed or stylized aesthetics, cutaway views, visible internal mechanisms, unusual colors, minor jitter, and class-specific features (gear teeth on the rim, planetary-gear configurations, robot articulated joints, glowing accents, exposed wiring, etc.) are NEVER defects.

When in doubt, always answer 'no'. Flag 'yes' only for defects that would stop someone scrolling past on social media to say "wait, that's wrong."

Respond with exactly one line. Start with "no" if the {cls} is plausible; otherwise start with "yes" followed by a brief description of which part is catastrophically broken."""


_MECH_KEYWORDS = ("gear", "robot", "robotic", "mechanical", "machine")


class _V12Dispatcher:
    """Acts like a str template for .format(cls=...); at call time it
    routes to the BIO or MECH V12 variant based on the class string."""
    def format(self, cls=None, **kwargs):
        c = (cls or kwargs.get("cls") or "").lower()
        is_mech = any(kw in c for kw in _MECH_KEYWORDS)
        tpl = PROMPT_V12_MECH if is_mech else PROMPT_V12_BIO
        return tpl.format(cls=cls)


PROMPT_V12 = _V12Dispatcher()


PROMPTS = {
    "v12": PROMPT_V12,
}


# ============== CLASS LABEL ==============


def class_label(track):
    """Return coarse class label."""
    head = track.split("_")[0].lower()
    return {
        "bear": "bear", "camel": "camel", "cat": "cat", "cow": "cow",
        "deer": "deer", "elephant": "elephant", "pig": "pig",
        "tiger": "tiger", "wolf": "wolf", "zebra": "zebra",
        "dancer": "human dancer",
        "gear": "mechanical gear (toothed wheel)",
        "robot": "robot",
    }.get(head, head)


# ============== ANSWER PARSING ==============


def parse_answer(text):
    t = text.strip().strip("'\"").strip()
    first = re.match(r"\s*(yes|no)\b", t, re.I)
    if not first:
        return None, text.strip()[:80]
    is_defect = first.group(1).lower() == "yes"
    rest = t[first.end():].strip()
    rest = re.sub(r"^\s*[—\-–:,\.\s]+\s*", "", rest)
    return is_defect, rest.strip()[:120]
