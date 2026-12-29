# RotoMate 1.3

RotoMate is a macOS video rotoscoping application for standalone clips and DaVinci Resolve. Mark a subject with a bounding box and foreground/background points, preview the mask, track it through a clip, and export ProRes 4444 MOV or VP9 WebM with alpha, or H.264 MP4 with a black background.

## Install

You need macOS, internet access, and several GB of free space. Homebrew is only needed when Python 3.12 or FFmpeg is missing. Resolve integration requires DaVinci Resolve 21.0.4 or later.

1. Extract the archive.
2. Double-click **Install RotoMate.command**. It copies RotoMate to `~/Applications/RotoMate`, installs Python 3.12 and FFmpeg through Homebrew if needed, downloads Meta's SAM 2.1 small checkpoint, prepares the app, and installs the DaVinci Resolve menu commands. macOS will ask for your administrator password to install Resolve's system menu scripts.
3. Restart DaVinci Resolve. The app and menu scripts stay in the installed folder, so the extracted archive can be moved or deleted after setup.

If the app launcher needs rebuilding, run `./build_macos_app.sh` with Apple's command-line developer tools installed. The launcher uses the adjacent Python environment and source files.

## Use with Resolve

1. Select one normal-speed video clip in a timeline.
2. Choose **Workspace → Scripts → Utility → RotoMate Selected Clip**.
3. Turn on **Draw subject box** and drag a rectangle around the subject for a strong initial selection. You can combine the box with green foreground points and red background points to include or exclude details.
4. Choose **Create / Update AI Mask** to preview the result. Add points and update as needed. Move to other frames to create corrections. Use Undo to reverse edits.
5. Optionally choose **Matte cleanup** to fill tiny holes or remove small specks, and set **Edge feather** from 0 to 8 pixels. Start around 2–4 px; higher values soften more and can blur fine hair or fabric. Use **Edge inset** from 0 to 2 px only when a bright fringe remains; 1 px may help, but can trim hair. The preview updates as you change cleanup, feather and inset, so compare it over a contrasting background before export. Preserve detail and zero feather keep the AI mask unchanged.
6. Choose an export quality and click **AI Track + Export**. Select MOV, WebM, or MP4 in the Save dialog. You can cancel an active export.
7. In Resolve choose **Workspace → Scripts → Utility → RotoMate Import Latest Export**. Place the imported clip above the source and align its start. The importer leaves the timeline unchanged.

## Standalone use

Choose **Open Video**, mark the subject, preview the mask, then choose **AI Track + Export**. Choose five seconds for a preview or zero for the complete source range.

## Supported workflow and limits

Use constant-frame-rate footage with a stable source-to-timeline mapping. Retimed, compound, multicam and variable-frame-rate clips may require rendering a constant-frame-rate source copy first. MOV and WebM contain RGB and alpha; MP4 is H.264 with transparency composited onto black. Exports do not include audio. ProRes 4444 MOV is recommended for Resolve compositing. Tracking quality varies with occlusion, motion, scene cuts and subject visibility. Review the matte and frame alignment before final delivery.

## Test gallery and setup help

See the [real-footage test gallery](docs/gallery/index.html) for runner and walker clips, still frames, settings, and review notes. The in-app mask preview is also the export quality preview: adjust cleanup, feather and edge inset before rendering, and inspect the subject against contrasting colors.

## Verification

Three-frame SAM 2 smoke exports passed for point and box prompts across ProRes 4444 MOV, VP9 WebM with alpha, and H.264 MP4. Highest quality ProRes, matte cleanup, preview updates, and undo passed checks. A short box-guided real-footage export also passed; see [VERIFICATION.md](VERIFICATION.md) for measured scope and limits.

Run the checks after setup.

```sh
.venv/bin/python tests/smoke_render.py
.venv/bin/python tests/smoke_ui.py
.venv/bin/python tests/test_cancel.py
python3 tests/run_resolve_tests.py
```

The last test uses LuaJIT from the installed Resolve application. Set `ROTOMATE_LUA_LIBRARY` if it lives elsewhere.

## Troubleshooting

- **macOS says the installer cannot be opened:** in Finder, Control-click **Install RotoMate.command**, choose **Open**, and confirm the macOS prompt. Only do this for the RotoMate package you downloaded from the project page.
- **The app opens but has no model:** connect to the internet and rerun the installer so it can download SAM 2.1 weights. The model is several GB; keep the Mac awake until setup finishes.
- **The Resolve menu is missing:** confirm Resolve 21.0.4 or later, run **Install RotoMate Resolve.command**, enter the administrator password when macOS asks, then fully quit and reopen Resolve.
- **The preview is too soft:** reduce feather to 2–4 px or 0 px. Keep edge inset at 0 unless you see a bright fringe; a 1 px inset can cut away fine hair.
- **A small island remains in the matte:** try **Remove small specks** or **Fill holes + remove specks**, then inspect hair, fingers and gaps so cleanup does not remove real details.
- **Export is slow or too large:** use Faster or Balanced quality and a short preview section first. Highest quality ProRes uses more disk space.

- If Resolve cannot find RotoMate, rerun the Resolve installer from the project folder and restart Resolve.
- If setup cannot find Python or FFmpeg, confirm `python3.12 --version` and `ffprobe -version` work in Terminal.
- CPU processing can take longer when Metal acceleration is unavailable.
- Resolve launch logs are stored in `~/Movies/RotoMate/Handoffs`. Export records are stored in `~/Movies/RotoMate/Exports`.

## License and attribution

RotoMate-specific code is MIT licensed. Meta SAM 2 retains the licenses in `vendor/sam2`. Model weights are downloaded separately from Meta. DaVinci Resolve is a Blackmagic Design product. RotoMate is independent.
