# RotoMate

Experimental AI-assisted video rotoscoping for macOS and DaVinci Resolve, powered by Meta SAM 2.1.

## Download and install

Download **RotoMate-source.zip** from this repository and extract it. The archive contains the complete source tree, including the Resolve scripts, setup tools, and third-party notices.

Open Terminal in the extracted RotoMate folder and run `./setup_macos.sh`. You need Python 3.12, FFmpeg, internet access, and several GB of free space. Setup downloads the SAM 2.1 small checkpoint from Meta and installs dependencies.

Run `.venv/bin/python rotomate_sam2.py` for standalone use. For Resolve integration, run `./"Install RotoMate Resolve.command"` and restart Resolve 21.0.4 or later. Select a normal-speed clip and use Workspace → Scripts → Utility → RotoMate Selected Clip.

## Limitations

This is experimental software. Variable-frame-rate and ambiguous retimed clips are unsupported. Test a short clip in Resolve before using the output in a final edit.

## Source and licenses

The complete editable source is in the ZIP. RotoMate-specific code is MIT licensed. SAM 2 is distributed under the licenses included in `vendor/sam2` in the archive. Model weights are downloaded from Meta during setup. DaVinci Resolve is a Blackmagic Design product. This project is independent.

## Project page

The root `index.html` is a static project landing page that can be hosted with GitHub Pages.
