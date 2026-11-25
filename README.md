# M3 Animation Video: Gaussian Elimination (solving a 3 × 3 system)

**Student:** Dakshraj Bole · **ID:** e25b070565
**Course:** Linear Algebra and Calculus (M3), Internal Assessment, Project Option 1 (Animation Video)
**Concept:** Gaussian elimination (Linear Algebra)

**Learning objective:** By the end of this video, the viewer will be able to explain how elementary row operations turn a 3 × 3 system into echelon form, why they never change the solution set, and how back substitution finds the solution.

## Repository contents

| File | What it is |
|---|---|
| `e25b070565_Video.mp4` | Final video: 1920 × 1080, 16:9, 30 fps, about 5 min 50 s, with voice-over narration |
| `e25b070565_Storyboard.pdf` | Six-scene storyboard and the full timed narration script |
| `e25b070565_Code/gaussian_elimination.py` | Animation source: draws every frame with Matplotlib and encodes it with FFmpeg |
| `e25b070565_Code/narration.py` | Narration script and timing; the animation and captions are timed from this file |
| `e25b070565_Code/make_storyboard.py` | Builds the storyboard PDF from the same script |
| `e25b070565_Code/add_narration.py` | Lines up the recorded narration with the captions and adds it to the video |
| `e25b070565_Code/captions.srt` | Captions for the narration |
| `e25b070565_Code/assets/narration.opus` | My recorded voice-over |

## Video outline

| # | Scene | Time | What happens |
|---|---|---|---|
| 1 | Hook | 0:00–0:37 | Opening frame. Guessing a solution (3, 1, 2) passes two equations but fails the third. |
| 2 | Concept introduction | 0:37–1:37 | Ax = b, the augmented matrix [A \| b], the three elementary row operations, echelon form, learning objective. |
| 3 | Visual intuition | 1:37–2:43 | Two lines meeting at (2, 1). The row replacement R2 ← R2 − cR1 rotates a line about the solution point without moving the solution. |
| 4 | Worked example | 2:43–4:23 | Step-by-step elimination of the 3 × 3 system with every intermediate calculation, then back substitution. |
| 5 | Interpretation | 4:23–5:14 | Three planes meeting at (1, 2, 3); pivots decide one, infinitely many or no solutions; check by substitution. |
| 6 | Summary & credits | 5:14–5:49 | Three takeaways, references, tools, AI disclosure, closing frame. |

## The mathematics

System: 2x + 3y + z = 11, x + y + z = 6, x − y + 2z = 5

```
[ 2  3  1 | 11 ]   R1 <-> R2        [ 1  1  1 |  6 ]
[ 1  1  1 |  6 ]   R2 <- R2 - 2R1   [ 0  1 -1 | -1 ]
[ 1 -1  2 |  5 ]   R3 <- R3 - R1    [ 0  0  1 |  3 ]
                   R3 <- R3 + 2R2
                   R3 <- (-1)R3
```

Back substitution: z = 3, then y − z = −1 gives y = 2, then x + y + z = 6 gives x = 1.
Check: 2(1) + 3(2) + 3 = 11, 1 + 2 + 3 = 6, 1 − 2 + 2(3) = 5.

Why row operations are safe: each one can be undone (swap again, multiply by 1/k, subtract cRj again), so any solution of the old system solves the new one and vice versa. The solution set never changes.

## How to rebuild the video

Requirements: Python 3, `numpy`, `matplotlib`, and `ffmpeg` on the PATH (`reportlab` for the storyboard). The fonts used are Fira Sans and DejaVu Sans.

```bash
cd e25b070565_Code
python gaussian_elimination.py --preview 12 200   # optional: save two still frames to build/
python gaussian_elimination.py                    # renders build/Video_silent.mp4 (one file per scene, then joined)
python add_narration.py build/Video_silent.mp4 assets/narration.opus ../e25b070565_Video.mp4 1.55   # my recorded voice, delayed 2.35 s to match the captions
python make_storyboard.py ../e25b070565_Storyboard.pdf
```

## Credits and AI disclosure

- **References:** G. Strang, *Introduction to Linear Algebra* (Wellesley-Cambridge Press); D. C. Lay, *Linear Algebra and Its Applications* (Pearson).
- **Tools:** Python, NumPy, Matplotlib, FFmpeg. **Music:** none.
- **AI disclosure:** The script, storyboard and animation code were created with the help of Claude (Anthropic AI). The narration is recorded in my own voice. All calculations were checked by substituting the solution back into the original equations.
