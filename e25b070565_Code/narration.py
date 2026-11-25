"""
Narration script + timing for "Gaussian Elimination: solving a 3x3 system".
Author: Dakshraj Bole (e25b070565)

Every scene is a list of beats. One beat = one narration line (one caption).
A beat lasts  words / WPS + GAP  seconds (or its minimum, if larger), so the
animation is timed to a calm speaking pace of about 144 words per minute.
The renderer and the storyboard both read their timing from this file.
"""

WPS = 2.4    # narration speed, words per second
GAP = 0.6    # pause after each line (s)
LEAD = 0.8   # quiet fade-in at the start of each scene (s)
TAIL = 0.9   # hold at the end of each scene (s)

# (narration line, minimum duration in seconds or 0)
SCENES = [
    {"key": "hook", "title": "Hook", "beats": [
        ("Hi, I'm Dakshraj Bole, and this video is about Gaussian elimination.", 5.5),
        ("Here are three equations with three unknowns: x, y and z.", 0),
        ("We could guess. Try x = 3, y = 1, z = 2. The first equation works, "
         "the second works, but the third one fails.", 0),
        ("Guessing gets hopeless fast. Is there a step-by-step method that always works, "
         "so mechanical that even a computer can follow it?", 0),
        ("There is, and it's called Gaussian elimination. Let's build it.", 0),
    ]},
    {"key": "concept", "title": "Concept Introduction", "beats": [
        ("First, notation. Any linear system can be written as A x = b.", 0),
        ("A is the coefficient matrix, x is the vector of unknowns, "
         "and b holds the right-hand sides.", 0),
        ("Only the numbers matter, so we glue A and b into one augmented matrix. "
         "Each row is one equation, which we call R1, R2 and R3.", 0),
        ("We are allowed exactly three moves, the elementary row operations: swap two rows, "
         "multiply a row by a non-zero number, or add a multiple of one row to another.", 0),
        ("Our goal is echelon form: a staircase where every entry below each leading entry, "
         "called a pivot, is zero.", 10.0),
        ("By the end, you'll be able to explain how these moves solve a 3 by 3 system, "
         "and why they never change the answer.", 0),
    ]},
    {"key": "intuition", "title": "Visual Intuition", "beats": [
        ("Before the algebra, let's see why this works with a smaller system: "
         "two equations, two unknowns.", 0),
        ("Each equation is a line: x + y = 3 in blue, and x - y = 1 in green.", 0),
        ("The solution is the point on both lines: (2, 1).", 5.0),
        ("Now a row replacement: subtract c times R1 from R2, and let c grow from 0 to 1.", 0),
        ("The green line swings, but it stays pinned to the solution, because any point "
         "satisfying both equations also satisfies their combination.", 0),
        ("At c = 1, x is eliminated: minus 2y = minus 2, so y = 1.", 0),
        ("Substituting back into x + y = 3 gives x = 2. "
         "That's elimination, then back substitution.", 0),
        ("Every row operation can be undone, so no solution is ever gained or lost. "
         "In 3D, lines become planes, but the idea is identical.", 0),
    ]},
    {"key": "example", "title": "Worked Example", "beats": [
        ("Now our 3 by 3 system, written as an augmented matrix.", 0),
        ("Step one: we want a pivot of 1 in the top-left corner to keep the arithmetic clean, "
         "so we swap R1 and R2.", 0),
        ("Step two: clear the 2 below the pivot. R2 becomes R2 minus 2 R1.", 0),
        ("2 minus 2 is 0, 3 minus 2 is 1, 1 minus 2 is minus 1, and 11 minus 12 is minus 1.", 10.8),
        ("Step three: R3 becomes R3 minus R1, which gives 0, minus 2, 1 and minus 1.", 8.0),
        ("The first column is now clear. The next pivot is the 1 in row two, column two.", 0),
        ("Step four: R3 becomes R3 plus 2 R2. Minus 2 plus 2 is 0, 1 minus 2 is minus 1, "
         "and minus 1 minus 2 is minus 3.", 0),
        ("Step five: multiply R3 by minus 1, so the last row reads 0, 0, 1, 3.", 8.5),
        ("This is echelon form: a staircase of pivots, with zeros below every pivot.", 6.5),
        ("Now back substitution, from the bottom up. Row three says z = 3.", 0),
        ("Row two says y minus z = minus 1, so y = 2.", 0),
        ("Row one says x + y + z = 6, so x = 6 minus 2 minus 3, which is 1.", 10.5),
    ]},
    {"key": "interpretation", "title": "Interpretation", "beats": [
        ("So what do these numbers mean? The solution is x = 1, y = 2, z = 3.", 0),
        ("Geometrically, each equation is a plane in 3D space, and all three planes meet "
         "at exactly one point: (1, 2, 3).", 10.5),
        ("It's the only solution because there's a pivot in every column, "
         "so there are no free variables.", 0),
        ("A row of all zeros would have meant a free variable and infinitely many solutions. "
         "A row saying 0 = 5 would mean no solution at all.", 0),
        ("And it checks out: 2 plus 6 plus 3 is 11, 1 plus 2 plus 3 is 6, "
         "and 1 minus 2 plus 6 is 5.", 0),
    ]},
    {"key": "summary", "title": "Summary & Credits", "beats": [
        ("To recap, three takeaways.", 2.8),
        ("One: write the system as an augmented matrix.", 4.2),
        ("Two: row operations change the equations but never the solution set, "
         "because each one can be undone.", 0),
        ("Three: eliminate below each pivot to reach echelon form, then back-substitute. "
         "The pivots tell you whether there's one solution, infinitely many, or none.", 0),
        ("References, tools and my AI disclosure are on screen. Thanks for watching!", 8.5),
    ]},
]


def beat_duration(text, min_d=0.0):
    return max(min_d, len(text.split()) / WPS + GAP)


def build_timeline():
    """Return (list of scene dicts with absolute start + local beat starts, total seconds)."""
    t = 0.0
    out = []
    for i, sc in enumerate(SCENES):
        starts, durs = [], []
        local = LEAD
        for text, mind in sc["beats"]:
            d = beat_duration(text, mind)
            starts.append(local)
            durs.append(d)
            local += d
        dur = local + TAIL
        out.append(dict(index=i, key=sc["key"], title=sc["title"], start=t, duration=dur,
                        beat_starts=starts, beat_durs=durs,
                        texts=[b[0] for b in sc["beats"]]))
        t += dur
    return out, t


def _srt_time(s):
    ms = int(round(s * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    sec, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def write_srt(path):
    """Captions file: one entry per narration line, timed to the video."""
    timeline, _ = build_timeline()
    n = 1
    lines = []
    for sc in timeline:
        for st, d, text in zip(sc["beat_starts"], sc["beat_durs"], sc["texts"]):
            a = sc["start"] + st
            b = a + d - 0.12
            lines += [str(n), f"{_srt_time(a)} --> {_srt_time(b)}", text, ""]
            n += 1
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def fmt_clock(s):
    return f"{int(s // 60)}:{int(s % 60):02d}"


if __name__ == "__main__":
    tl, total = build_timeline()
    words = sum(len(t.split()) for sc in SCENES for t, _ in sc["beats"])
    for sc in tl:
        print(f"Scene {sc['index'] + 1} {sc['title']:<22} {fmt_clock(sc['start'])} "
              f"- {fmt_clock(sc['start'] + sc['duration'])}  ({sc['duration']:.1f} s)")
    print(f"Total {total:.1f} s = {fmt_clock(total)}, {words} words")
