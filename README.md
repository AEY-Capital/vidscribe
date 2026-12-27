# vidscribe

Turn a video link into something you can actually read: a timestamped transcript, every distinct
key frame, sheets of the slides that were shown, and the top comments.

Built for talks, tutorials and screen recordings where the important part is on a slide for one
second and the explanation is spoken. Hand the output folder to yourself, a colleague or an LLM
instead of re-watching the video.

```
vidscribe "https://www.youtube.com/watch?v=..." --maxh 1080
```

```
vidscribe_out/<video id>/
  transcript.md        timestamped paragraphs (+ chapters if the video has them)
  transcript.json      the same text as segments: start, text, and end when Whisper ran
  transcript.srt       subtitles, written when Whisper transcribed the audio
  description.txt      the video description
  comments.md          top 60 comments by likes
  frames/              every new view, named NNNN_mm-ss.jpg
  slides/sheet_NN.jpg  non-speaker frames, 6 per sheet, large enough to read
  contact_sheet_NN.jpg overview, 12 frames per sheet
  frames_at/           full-resolution stills at the times given with --at
  meta.json            title, uploader, date, duration, counts, frame list
```

## How it works

- **Download** through [yt-dlp](https://github.com/yt-dlp/yt-dlp), so YouTube, Instagram, X, Vimeo and
  everything else yt-dlp supports works. Local video files work too.
- **Transcript:** manual subtitles first, then automatic subtitles (rolling-window duplicates removed),
  and only if neither exists a local transcription with [faster-whisper](https://github.com/SYSTRAN/faster-whisper).
  Original-language tracks are preferred over YouTube's machine translations.
- **Key frames:** the video is sampled at 4 frames/s at 160x90. A new view starts when more than 2 % of
  pixels change noticeably; the middle frame of each view is kept. Duplicates are only compared against
  the last few kept frames, so dark slides that look alike from far apart are not thrown away, and a
  slide shown for one second is still captured.
- **Slides vs. speaker:** frames close to the video's median frame are treated as the talking-head shot;
  everything else goes onto readable slide sheets.

## Install

```
pip install git+https://github.com/AEY-Capital/vidscribe
```

Python 3.10+. ffmpeg is bundled through `imageio-ffmpeg`. For some YouTube formats yt-dlp needs a
JavaScript runtime: `pip install "vidscribe[deno] @ git+https://github.com/AEY-Capital/vidscribe"`
or install [deno](https://deno.com) yourself.

The project is not on PyPI; the package called `vidscribe` there is an unrelated tool.

## Options

| option | default | meaning |
|---|---|---|
| `--out DIR` | `vidscribe_out` | output root (env `VIDSCRIBE_OUT`) |
| `--whisper MODEL` | `small` | faster-whisper model: tiny, base, small, medium, large-v3 |
| `--device` | `cpu` | `cuda` if you have a GPU |
| `--langs` | `en-orig,en,de-orig,de` | subtitle languages to try, in order |
| `--maxh N` | `720` | max video height; 1080 keeps small slide text readable |
| `--t-new X` | `0.02` | changed-pixel share that starts a new view; lower = more frames |
| `--frames N` | `0` | thin the key frames to N (0 = keep every view) |
| `--at 8:33,9:58` | | extra full-resolution stills at these times |
| `--cookies FILE` | | Netscape `cookies.txt` (env `VIDSCRIBE_COOKIES`), see below |
| `--proxy URL` | | e.g. `socks5://127.0.0.1:1080` (env `VIDSCRIBE_PROXY`) |
| `--keep-video` | off | keep the downloaded mp4 |
| `--no-comments` | off | skip comments |

## Logins, bot checks and cookies

Instagram returns nothing without a login, and YouTube often asks servers in data centres to
"sign in to confirm you're not a bot". In both cases pass a cookie file exported from a browser where
you are logged in (for example with a "cookies.txt" browser extension). Use a secondary account, keep the
file private, and respect the terms of the sites you download from. YouTube rotates session cookies
while the account is open in a browser; exporting from a private window and closing it right away keeps
the file valid longer.

## Tips

- Run once without `--at`, look at the contact sheets, then pull the interesting moments sharp with `--at`.
- Fast-moving videos produce many frames; raise `--t-new` (e.g. `0.05`) for a leaner selection.
- Asking YouTube for many subtitle languages at once triggers HTTP 429, so only a short list is requested.
- Voice activity detection needs `onnxruntime`; without it vidscribe transcribes the whole audio, which is
  only slower.
- If Python exits silently while loading the Whisper model on Windows, pin `pip install "ctranslate2==4.5.0" "setuptools<81"`.

## Development

```
pip install -e ".[test]"
pytest
```

The tests build tiny videos with ffmpeg and need neither network nor a Whisper model.

## License

MIT
