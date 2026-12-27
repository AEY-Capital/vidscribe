"""vidscribe: turn a video link (or a local file) into a transcript, key frames, slide sheets and top comments.

    vidscribe <URL | local video file> [--out DIR] [--whisper small] [--maxh 720] [--at 8:33,9:58] [--cookies FILE]

Output: <out>/<video id>/
    meta.json, description.txt, transcript.md (timestamped), transcript.json, transcript.srt (Whisper only),
    frames/NNNN_mm-ss.jpg,
    slides/sheet_NN.jpg, contact_sheet_NN.jpg, comments.md, frames_at/ (with --at)

Transcript priority: manual subtitles > automatic subtitles > local Whisper (faster-whisper, CPU by default).
Downloads go through yt-dlp, so every site yt-dlp supports works (YouTube, Instagram, X, Vimeo, ...).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
SUB_RANK = ["en-orig", "en", "de-orig", "de"]  # original language before machine translation


def ydl_opts(args, out, extra=None):
    o = {"outtmpl": str(out / "%(id)s.%(ext)s"), "quiet": True, "no_warnings": True,
         "ffmpeg_location": FFMPEG, "noprogress": True}
    if shutil.which("deno"):  # yt-dlp needs a JS runtime for some YouTube formats
        o["js_runtimes"] = {"deno": {}}
    if args.cookies and Path(args.cookies).exists():
        o["cookiefile"] = args.cookies
    if args.proxy:
        o["proxy"] = args.proxy
    o.update(extra or {})
    return o


def ffmpeg_read(video, *args):
    """Decode through ffmpeg and return raw bytes. Fails loudly instead of returning an empty result."""
    r = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-i", str(video), *args, "-"], capture_output=True)
    if r.returncode and not r.stdout:
        err = r.stderr.decode(errors="replace").strip().splitlines()
        raise SystemExit(f"vidscribe: ffmpeg could not read {video}: {err[-1] if err else 'unknown error'}")
    return r.stdout


def has_audio(video):
    """True if ffmpeg lists an audio stream (bundled ffmpeg comes without ffprobe)."""
    r = subprocess.run([FFMPEG, "-hide_banner", "-i", str(video)], capture_output=True)
    return re.search(r"^\s*Stream #.*: Audio:", r.stderr.decode(errors="replace"), re.M) is not None


def ts(sec):
    sec = int(sec)
    return f"{sec // 3600:d}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60:d}:{sec % 60:02d}"


def vtt_to_lines(path):
    """De-duplicate auto subtitles (VTT): YouTube repeats every line in a rolling window."""
    txt = Path(path).read_text(encoding="utf8", errors="ignore")
    out, last = [], ""
    for blk in txt.split("\n\n"):
        m = re.search(r"(\d+):(\d+):(\d+)\.\d+ -->", blk)
        if not m:
            continue
        t = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
        lines = [re.sub(r"<[^>]+>", "", line).strip() for line in blk.splitlines()[1:]]
        for line in (x for x in lines if x and "-->" not in x):
            if line != last and not (last and line in last):
                out.append((t, line))
                last = line
    return out


def group_paragraphs(lines, every=30):
    """Group lines into paragraphs of roughly `every` seconds, preferably ending on a full sentence."""
    paras, cur, t0 = [], [], None
    for t, line in lines:
        if t0 is None:
            t0 = t
        cur.append(line)
        if (t - t0 >= every and line.rstrip().endswith((".", "?", "!"))) or t - t0 >= every * 2:
            paras.append((t0, " ".join(cur)))
            cur, t0 = [], None
    if cur:
        paras.append((t0, " ".join(cur)))
    return paras


def srt_time(sec):
    ms = round(sec * 1000)
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def to_srt(segments):
    return "\n".join(f"{i}\n{srt_time(s['start'])} --> {srt_time(s['end'])}\n{s['text']}\n"
                     for i, s in enumerate(segments, 1))


def whisper(video, model, device="cpu", compute_type="int8"):
    """Local transcription with faster-whisper: ([{start, end, text}], language). Audio is decoded with ffmpeg."""
    import numpy as np
    from faster_whisper import WhisperModel
    raw = ffmpeg_read(video, "-ac", "1", "-ar", "16000", "-f", "f32le")
    audio = np.frombuffer(raw, np.float32)
    wm = WhisperModel(model, device=device, compute_type=compute_type)
    try:
        segs, info = wm.transcribe(audio, vad_filter=True)
        segs = list(segs)
    except RuntimeError:  # Silero VAD (onnxruntime) unavailable -> transcribe without VAD
        segs, info = wm.transcribe(audio, vad_filter=False)
        segs = list(segs)
    return [{"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip()} for s in segs], info.language


def frames(video, outdir, n=0, fps=4, t_new=0.02, t_dup=0.01, min_len=1, recent=8):
    """Keep every new view once, including briefly shown and dark text slides.

    The video is sampled at `fps` frames/s as 160x90 grayscale. Change = share of pixels whose gray value moves
    by more than 25. A new view starts when the change against the current view's anchor exceeds `t_new`; the
    middle frame of each view is kept. Duplicates are only checked against the last `recent` kept frames, so
    similar-looking dark slides far apart in the video are not lost. `n` > 0 thins the result to n frames.
    """
    import numpy as np
    fd = outdir / "frames"
    shutil.rmtree(fd, ignore_errors=True)
    fd.mkdir(parents=True)
    raw = ffmpeg_read(video, "-vf", f"fps={fps},scale=160:90,format=gray", "-f", "rawvideo")
    g = np.frombuffer(raw, np.uint8).reshape(-1, 90, 160).astype(np.int16)
    if not len(g):
        return []

    def chg(i, j):
        return (np.abs(g[i] - g[j]) > 25).mean()

    segs, start = [], 0
    for i in range(1, len(g)):
        if chg(i, start) > t_new:
            segs.append((start, i))
            start = i
    segs.append((start, len(g)))
    reps = []
    for a, b in segs:
        if b - a < min_len:
            continue
        m = (a + b - 1) // 2
        if any(chg(m, r) < t_dup for r in reps[-recent:]):
            continue
        reps.append(m)
    if n and len(reps) > n:
        reps = [reps[round(i * (len(reps) - 1) / (n - 1))] for i in range(n)]
    final = []
    for i, m in enumerate(reps):
        t = (m + 0.5) / fps
        dst = fd / f"{i:04d}_{int(t) // 60:02d}-{int(t) % 60:02d}.jpg"
        subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(video),
                        "-frames:v", "1", "-q:v", "2", str(dst)])
        if dst.exists():
            final.append((t, dst))
    return final


def split_speaker(final, outdir, thr=22.0):
    """Speaker shots = close to the video's median frame (32x18 colour). Everything else -> slides/ sheets of 6."""
    import numpy as np
    from PIL import Image, ImageDraw
    if not final:
        return [], []
    th = np.stack([np.asarray(Image.open(f).convert("RGB").resize((32, 18))).astype(np.float32) for _, f in final])
    dist = np.abs(th - np.median(th, 0)).mean((1, 2, 3))
    speaker = dist < thr
    if speaker.mean() < 0.3:  # no dominant speaker shot -> treat everything as slides
        speaker[:] = False
    sd = outdir / "slides"
    shutil.rmtree(sd, ignore_errors=True)
    sd.mkdir()
    sl = [(t, f) for (t, f), s in zip(final, speaker) if not s]
    sheets = []
    for k in range(0, len(sl), 6):
        chunk = sl[k:k + 6]
        ims = [Image.open(f) for _, f in chunk]
        w = 960
        h = int(w * ims[0].height / ims[0].width)
        sheet = Image.new("RGB", (2 * w, 3 * (h + 26)), "white")
        d = ImageDraw.Draw(sheet)
        for j, ((t, f), im) in enumerate(zip(chunk, ims)):
            x, y = (j % 2) * w, (j // 2) * (h + 26)
            sheet.paste(im.resize((w, h)), (x, y + 26))
            d.text((x + 6, y + 6), f"{ts(t)}  {f.name}", fill="black")
        p = sd / f"sheet_{k // 6 + 1:02d}.jpg"
        sheet.save(p, quality=88)
        sheets.append(p)
    return sl, sheets


def contact_sheets(final, outdir, per=12, cols=4):
    from PIL import Image, ImageDraw
    sheets = []
    for s in range(0, len(final), per):
        chunk = final[s:s + per]
        ims = [Image.open(f) for _, f in chunk]
        w, h = 480, int(480 * ims[0].height / ims[0].width)
        rows = (len(ims) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * w, rows * (h + 22)), "white")
        d = ImageDraw.Draw(sheet)
        for i, ((t, _), im) in enumerate(zip(chunk, ims)):
            x, y = (i % cols) * w, (i // cols) * (h + 22)
            sheet.paste(im.resize((w, h)), (x, y + 22))
            d.text((x + 4, y + 4), ts(t), fill="black")
        p = outdir / f"contact_sheet_{s // per + 1:02d}.jpg"
        sheet.save(p, quality=85)
        sheets.append(p)
    return sheets


def parse_time(tok):
    parts = [float(x) for x in tok.strip().split(":")]
    return sum(v * 60 ** i for i, v in enumerate(reversed(parts)))


def build_parser():
    ap = argparse.ArgumentParser(prog="vidscribe", description=__doc__.split("\n")[0])
    ap.add_argument("src", help="video URL (anything yt-dlp supports) or a local video file")
    ap.add_argument("--out", default=os.environ.get("VIDSCRIBE_OUT", "vidscribe_out"), help="output root directory")
    ap.add_argument("--cookies", default=os.environ.get("VIDSCRIBE_COOKIES"),
                    help="Netscape cookies.txt for sites that need a login or block data-centre IPs")
    ap.add_argument("--proxy", default=os.environ.get("VIDSCRIBE_PROXY"), help="e.g. socks5://127.0.0.1:1080")
    ap.add_argument("--whisper", default="small", help="faster-whisper model (tiny, base, small, medium, large-v3)")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--langs", default=",".join(SUB_RANK), help="subtitle languages to try, in order of preference")
    ap.add_argument("--maxh", type=int, default=720, help="max video height (1080 keeps small text readable)")
    ap.add_argument("--frames", type=int, default=0, help="thin key frames to N (0 = keep every new view)")
    ap.add_argument("--t-new", type=float, default=0.02, help="changed-pixel share that starts a new view (lower = more frames)")
    ap.add_argument("--min-len", type=int, default=1, help="minimum view length in 0.25 s steps")
    ap.add_argument("--at", default="", help="extra full-resolution stills at these times, e.g. 8:33,9:58 -> frames_at/")
    ap.add_argument("--keep-video", action="store_true", help="keep the downloaded video file")
    ap.add_argument("--no-comments", action="store_true", help="skip fetching comments")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    import yt_dlp
    root = Path(a.out)
    local = Path(a.src).exists()
    if local:
        video = Path(a.src)
        vid = video.stem
        out = root / vid
        out.mkdir(parents=True, exist_ok=True)
        meta = {"id": vid, "source": str(video)}
        subs = sorted(video.parent.glob(f"{vid}.*.vtt"))  # subtitles lying next to the file
    else:
        tmp = root / "_tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        with yt_dlp.YoutubeDL(ydl_opts(a, tmp, {"skip_download": True, "getcomments": not a.no_comments,
                                               "extractor_args": {"youtube": {"max_comments": ["200", "all", "0"]}}})) as y:
            info = y.extract_info(a.src, download=False)
        vid = info["id"]
        out = root / vid
        out.mkdir(parents=True, exist_ok=True)
        meta = {k: info.get(k) for k in ["id", "title", "uploader", "channel", "channel_url", "upload_date", "duration",
                                         "view_count", "like_count", "comment_count", "webpage_url", "tags", "chapters"]}
        (out / "description.txt").write_text(info.get("description") or "", encoding="utf8")
        if info.get("comments"):
            cm = sorted(info["comments"], key=lambda c: -(c.get("like_count") or 0))[:60]
            (out / "comments.md").write_text(
                "\n".join(f"- ({c.get('like_count') or 0} likes) **{c.get('author')}**: {(c.get('text') or '').strip()}"
                          for c in cm), encoding="utf8")
        # Subtitles separately and error-tolerant (YouTube answers many languages at once with HTTP 429)
        if not list(out.glob(f"{vid}.*.vtt")):
            with yt_dlp.YoutubeDL(ydl_opts(a, out, {"skip_download": True, "writesubtitles": True,
                                                   "writeautomaticsub": True, "subtitleslangs": a.langs.split(","),
                                                   "subtitlesformat": "vtt", "ignoreerrors": True,
                                                   "sleep_interval_subtitles": 3})) as y:
                y.download([a.src])
        with yt_dlp.YoutubeDL(ydl_opts(a, out, {"format": f"bv*[height<={a.maxh}]+ba/b[height<={a.maxh}]/b",
                                               "merge_output_format": "mp4"})) as y:
            y.download([a.src])
        video = next(iter(sorted(out.glob(f"{vid}.mp4")) or sorted(out.glob(f"{vid}.*[!vt]"))), None)
        subs = sorted(out.glob(f"{vid}.*.vtt"))

    # Transcript
    rank = a.langs.split(",")
    src, lang, segments = None, None, []
    if subs:
        pref = sorted(subs, key=lambda f: next((i for i, k in enumerate(rank) if f.name.endswith(f".{k}.vtt")), 99))
        lines = vtt_to_lines(pref[0])
        segments = [{"start": t, "text": line} for t, line in lines]
        lang = pref[0].name.split(".")[-2]
        src = f"subtitles {pref[0].name}"
    elif video is not None and not has_audio(video):
        ffmpeg_read(video, "-frames:v", "1", "-f", "null")  # unreadable file -> clear error instead of an empty result
        lines, src = [], "none (video has no audio track)"
    elif video is not None:
        print(f"no subtitles -> Whisper {a.whisper}", flush=True)
        segments, lang = whisper(video, a.whisper, device=a.device)
        lines = [(s["start"], s["text"]) for s in segments]
        (out / "transcript.srt").write_text(to_srt(segments), encoding="utf8")
        src = f"Whisper {a.whisper} ({lang})"
    else:
        lines = []
    paras = group_paragraphs(lines)
    md = [f"# {meta.get('title') or meta['id']}", "",
          f"Source: {meta.get('webpage_url') or meta.get('source')} · Transcript: {src}", ""]
    if meta.get("chapters"):
        md += ["## Chapters", ""] + [f"- {ts(c['start_time'])} {c['title']}" for c in meta["chapters"]] + [""]
    md += ["## Transcript", ""] + [f"**{ts(t)}** · {p}\n" for t, p in paras]
    (out / "transcript.md").write_text("\n".join(md), encoding="utf8")
    (out / "transcript.json").write_text(json.dumps({"source": src, "language": lang, "segments": segments},
                                                    ensure_ascii=False, indent=1), encoding="utf8")

    # Frames
    fr = []
    if video is not None and Path(video).exists():
        fr = frames(video, out, a.frames, t_new=a.t_new, min_len=a.min_len)
        sl, sheets = split_speaker(fr, out)
        cs = contact_sheets(fr, out)
        meta["slides"] = len(sl)
        meta["slide_sheets"] = [p.name for p in sheets]
        meta["contact_sheets"] = [p.name for p in cs]
        meta["frames"] = [str(f.relative_to(out)) for _, f in fr]
        if a.at:
            fa = out / "frames_at"
            fa.mkdir(exist_ok=True)
            for tok in a.at.split(","):
                t = parse_time(tok)
                subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{t:.2f}", "-i", str(video),
                                "-frames:v", "1", "-q:v", "2", str(fa / f"{int(t) // 60:02d}-{int(t) % 60:02d}.jpg")])
        if not a.keep_video and not local:
            Path(video).unlink(missing_ok=True)
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str), encoding="utf8")
    print(f"OK {out}\n  transcript: {len(paras)} paragraphs ({src})\n  frames: {len(fr)}")


if __name__ == "__main__":
    main()
