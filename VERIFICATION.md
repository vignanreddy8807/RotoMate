# RotoMate 1.1 verification

Checked on macOS on 2026-12-28.

## Passed

- Real SAM 2 tracking and export of a three-frame synthetic clip to ProRes 4444 MOV with alpha.
- Real SAM 2 tracking and export to VP9 WebM with the WebM alpha flag.
- Real SAM 2 tracking and export to H.264 MP4, with the matte composited onto black.
- Faster, Balanced, and Highest quality encoder settings are wired to the export UI.
- Export frames stream directly to FFmpeg instead of writing a full PNG sequence first.
- Qt mask preview and undo smoke check.
- Cancellation smoke check; no output file remains after cancelling before processing.
- Resolve selection and handoff JSON checks.
- Python and installer shell syntax checks.
- Previous live Resolve checks confirmed menu visibility, selected-clip handoff and Media Pool import on this Mac.

## Notes

- ProRes 4444 MOV is the recommended format for DaVinci Resolve compositing. MP4 is opaque and uses a black background. WebM retains alpha for compatible editors and players.
- H.264 uses Apple's VideoToolbox encoder when a short capability check succeeds, and falls back to FFmpeg's x264 encoder when it does not.
- The new one-command installer was syntax-checked, but not run end-to-end here because it installs system-wide Resolve menu scripts and asks for administrator access. It installs the app under `~/Applications/RotoMate` and prepares the model and Python environment.
- The format checks use short synthetic clips. They do not measure matte quality on all real footage or guarantee WebM import support in every Resolve build.
- SAM 2 emitted its documented warning that optional connected-component post-processing was unavailable in this environment; tracking and exports still completed.
