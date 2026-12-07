import glob
import os
import sys

# winget installed FFmpeg and Deno, but their folders are not on PATH.
# Find them and add them to PATH for this script only.
_pkgs = os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages")
for _exe in ("Gyan.FFmpeg_*/*/bin/ffmpeg.exe", "DenoLand.Deno_*/deno.exe"):
    for _hit in glob.glob(os.path.join(_pkgs, _exe)):
        os.environ["PATH"] = os.path.dirname(_hit) + os.pathsep + os.environ["PATH"]

import yt_dlp  # noqa: E402  (import after PATH is set)


def check_max_quality(url):
    """Return the video's title and the highest resolution YouTube offers for it."""
    with yt_dlp.YoutubeDL({"quiet": True, "noplaylist": True}) as ydl:
        info = ydl.extract_info(url, download=False)
    heights = [
        f.get("height") or 0
        for f in info.get("formats", [])
        if f.get("vcodec") not in (None, "none")
    ]
    return info.get("title"), max(heights, default=0)


def download_4k(url, out_dir="downloads"):
    title, max_h = check_max_quality(url)
    print(f"Title: {title}")
    print(f"Best available: {max_h}p")
    if max_h < 2160:
        print("This video has no 4K version; downloading the best quality it has.")

    opts = {
        # best video up to 2160p (4K) + best audio, merged by FFmpeg
        "format": "bestvideo[height<=2160]+bestaudio/best[height<=2160]/best",
        "merge_output_format": "mkv",          # use "mp4" if you prefer
        "outtmpl": f"{out_dir}/%(title)s [%(height)sp].%(ext)s",
        "noplaylist": True,
        "concurrent_fragment_downloads": 4,    # faster download
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    print("Done.")


if __name__ == "__main__":
    link = sys.argv[1] if len(sys.argv) > 1 else input("YouTube URL: ").strip()
    download_4k(link)