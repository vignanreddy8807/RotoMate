# RotoMate 1.0

[Download the complete RotoMate package](RotoMate-source.zip) to get the Mac launcher, source files, Resolve integration and installer. See [the live verification report](VERIFICATION.md) for the tests run on DaVinci Resolve 21.2.2.

RotoMate is a macOS video rotoscoping application for standalone clips and DaVinci Resolve. Mark a subject with foreground and background points, preview the mask, track it through a clip, and export a ProRes 4444 movie with alpha.

## Install

You need macOS, Python 3.12, FFmpeg and FFprobe, internet access, and several GB of free space. Resolve integration requires DaVinci Resolve 21.0.4 or later.

1. Extract the complete archive to a permanent folder. Keep the project files together.
2. Install Python 3.12 and FFmpeg if needed. With Homebrew, run `brew install python@3.12 ffmpeg`.
3. Open Terminal in the extracted RotoMate folder and run `./setup_macos.sh`. Setup installs the local Python environment and downloads Meta's SAM 2.1 small checkpoint.
4. For standalone use, double-click `RotoMate.app` if included, or run `.venv/bin/python rotomate_sam2.py`.
5. For Resolve, run `./"Install RotoMate Resolve.command"`. macOS asks for administrator permission to add the scripts to Resolve’s system-wide Utility folder. Restart Resolve. Keep the project in its installed location. Rerun the installer if you move it.

If the app launcher needs rebuilding, run `./build_macos_app.sh` with Apple's command-line developer tools installed. The launcher uses the adjacent Python environment and source files.

## Use with Resolve

1. Select one normal-speed video clip in a timeline. If Resolve does not expose timeline selection, place the playhead over the desired video clip. The fallback uses the current video item at the playhead, which can be the uppermost visible clip.
2. Open RotoMate.app once, then choose **Workspace → Scripts → rotomate_selected_clip** in Resolve. The running app loads the selection automatically. If needed, choose **Load Resolve Clip** in RotoMate.
3. Left-click the subject to add green foreground points. Right-click unwanted areas to add red background points.
4. Choose **Create / Update AI Mask** to preview the result. Add points and update as needed. Move to other frames to create corrections. Use Undo to reverse edits.
5. Choose **AI Track + Export** and select a new MOV output path. You can cancel an active export. Keep enough free disk space for temporary frames.
6. In Resolve choose **Workspace → Scripts → rotomate_import_latest_export**. Place the imported clip above the source and align its start. The importer leaves the timeline unchanged.

## Standalone use

Choose **Open Video**, mark the subject, preview the mask, then choose **AI Track + Export**. Choose five seconds for a preview or zero for the complete source range.

## Supported workflow and limits

Use constant-frame-rate footage with a stable source-to-timeline mapping. Retimed, compound, multicam and variable-frame-rate clips may require rendering a constant-frame-rate source copy first. Output contains RGB and alpha without audio. Tracking quality varies with occlusion, motion, scene cuts and subject visibility. Review the matte and frame alignment before final delivery.

## Verification

On the development Mac, the installed clip script wrote a live Resolve handoff for a 48-frame, 24 fps timeline clip. The import script imported a rendered test movie and prevented a duplicate import. SAM 2 CPU tracking, ProRes alpha export, preview and undo, cancellation, connected components, and automatic handoff pickup were tested. Other machines and complex timeline effects require their own validation.

Run the checks after setup.

```sh
.venv/bin/python tests/smoke_render.py
.venv/bin/python tests/smoke_ui.py
.venv/bin/python tests/test_cancel.py
.venv/bin/python tests/test_components.py
.venv/bin/python tests/test_handoff_watch.py
python3 tests/run_resolve_tests.py
```

The last test uses LuaJIT from the installed Resolve application. Set `ROTOMATE_LUA_LIBRARY` if it lives elsewhere.

## Troubleshooting

- If Resolve cannot find RotoMate, rerun the Resolve installer from the project folder and restart Resolve.
- If setup cannot find Python or FFmpeg, confirm `python3.12 --version` and `ffprobe -version` work in Terminal.
- CPU processing can take longer when Metal acceleration is unavailable.
- App launcher logs are stored in `~/Movies/RotoMate/Logs`. Export records are stored in `~/Movies/RotoMate/Exports`.

## License and attribution

RotoMate-specific code is MIT licensed. Meta SAM 2 retains the licenses in `vendor/sam2`. Model weights are downloaded separately from Meta. DaVinci Resolve is a Blackmagic Design product. RotoMate is independent.
