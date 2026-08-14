# JobScroll

Look down at your phone too long and this opens a McDonald's application in
your browser. I built it as a joke. It ended up helping me focus while I was
studying, so here it is.

It watches your webcam and tracks your head angle. Tilt your head down for a
few seconds, like you're scrolling your phone in your lap, and a new tab
opens with a job application. Look back up and it resets, ready to catch you
again next time.

Everything is completely local. The webcam feed never leaves your machine,
nothing gets recorded, and the script doesn't phone home. The only thing it
ever writes to disk is a small face detection model, downloaded once on
first run.

## Setup

Clone it with git. There's a reason for that, explained below.

```
git clone https://github.com/<you>/JobScroll.git
cd JobScroll
pip install -r requirements.txt
python jobscroll.py
```

Or just double-click `Start.command` after installing the requirements once.

Press `q` in the preview window (or Ctrl+C in the terminal) to stop.

### macOS security prompt

If you downloaded this as a ZIP from GitHub (instead of `git clone`), two
things go wrong at once. macOS marks every file as "from the internet" and
blocks `Start.command` with an "unidentified developer" warning, and the ZIP
extraction also strips the executable permission off `Start.command`, so it
won't run even after the warning is cleared.

The easiest fix is cloning with `git clone` instead of using the "Download
ZIP" button. Git avoids both problems entirely.

If you already downloaded the ZIP, open Terminal and run this, replacing the
path with wherever you extracted it (usually your Downloads folder):

```
cd ~/Downloads/JobScroll-main
xattr -cr .
chmod +x Start.command
```

That clears the internet flag and restores the executable permission in one
shot. `Start.command` will run normally after that.

## Tuning

Open `jobscroll.py` and adjust the constants near the top:

- `PITCH_DOWN_THRESHOLD_DEG`: how far down your head needs to tilt (default 10°)
- `HOLD_SECONDS`: how long you need to hold that pose before it fires (default 1s)
- `COOLDOWN_SECONDS`: minimum gap between triggers (default 3s)
- `RESET_PITCH_DEG`: how level your head needs to be before it fires again (default 5°)
- `APPLICATION_URL`: swap for any URL you want

## Credit

The head-pose technique (MediaPipe face landmarks + OpenCV `solvePnP`) is a
common, publicly documented approach. This implementation was written fresh,
with the general method informed by these projects:

- [Drowsiness-Detection-and-Head-pose-Estimation](https://github.com/KarimIbrahim11/Drowsiness-Detection-and-Head-pose-Estimation)
- [realtime-head-pose-detection](https://github.com/hanifabd/realtime-head-pose-detection)

## Disclaimer

This is a joke project, not affiliated with, endorsed by, or connected to
McDonald's in any way. It just opens a link to McDonald's public careers
site. Swap `APPLICATION_URL` in `jobscroll.py` for anything else you like.

## License

MIT. See [LICENSE](LICENSE).
