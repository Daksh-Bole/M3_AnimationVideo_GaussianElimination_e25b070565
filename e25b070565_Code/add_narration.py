#!/usr/bin/env python3
"""
Adds the recorded narration to the silent video.
Lines up the first spoken word with the first caption, cleans the voice a little
(high-pass filter, gentle noise reduction, loudness normalisation) and muxes it
without re-encoding the video.

Usage: python add_narration.py build/Video_silent.mp4 narration.m4a ../e25b070565_Video.mp4 [extra_shift_s]
"""
import re
import subprocess
import sys

from narration import LEAD


def first_speech(path, noise_db=-35, min_sil=0.25):
    """Time (s) of the first sound louder than noise_db in the recording."""
    log = subprocess.run(["ffmpeg", "-hide_banner", "-i", path, "-af",
                          f"silencedetect=noise={noise_db}dB:d={min_sil}", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    starts = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", log)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", log)]
    if starts and starts[0] <= 0.05 and ends:
        return ends[0]
    return 0.0


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nw=1:nk=1", path], capture_output=True, text=True).stdout
    return float(out.strip())


def main():
    video, audio, out = sys.argv[1:4]
    extra = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    onset = first_speech(audio)
    shift = LEAD - onset + extra                 # > 0: delay the voice, < 0: cut the start
    vd = duration(video)
    af = []
    if shift >= 0:
        af.append(f"adelay={int(shift * 1000)}:all=1")
    else:
        af.append(f"atrim=start={-shift:.3f},asetpts=PTS-STARTPTS")
    af += ["highpass=f=80", "afftdn=nf=-25", "loudnorm=I=-16:TP=-1.5:LRA=11", "apad", f"atrim=0:{vd:.3f}"]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-i", audio,
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-af", ",".join(af),
                    "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-movflags", "+faststart", out],
                   check=True)
    print(f"speech starts at {onset:.2f}s in the recording; shifted by {shift:+.2f}s; wrote {out}")


if __name__ == "__main__":
    main()
