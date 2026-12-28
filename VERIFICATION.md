# RotoMate verification report

## Result

Core integration checks passed on macOS with DaVinci Resolve 21.2.2. The scripts ran inside the live Resolve Lua runtime, but Resolve did not show either new script in Workspace > Scripts after restart.

| Check | Result |
| --- | --- |
| Resolve clip handoff | Passed. The installed script wrote a 48-frame, 24 fps timeline selection with source frames 0–47. |
| Media Pool import | Passed. The live importer added the rendered test movie. |
| Duplicate import | Passed. A second run detected the existing movie. |
| SAM 2 inference and export | Passed. Real CPU tracking produced a 48-frame ProRes 4444 alpha movie. The updated pipeline also passed a three-frame render after the connected-component fix. |
| Preview and undo | Passed through the Qt event loop. |
| Cancellation | Passed. No output was left after cancellation before processing. |
| Automatic handoff pickup | Passed through the Qt event loop using a generated 48-frame clip. The app was also launched with the live Resolve handoff. |
| Resolve Scripts menu visibility | Failed. Passed after installing to the system-wide Utility folder. Resolve listed both actions after restart, the selected-clip action wrote a live 48-frame handoff, and the import action added a fresh test movie to the Media Pool. |
| Frame-range logic | Passed the Resolve Lua tests, including inclusive and exclusive source out points. |
| Connected components | Passed 8-connected component and hole-filling tests. |

## Changes made

The Resolve scripts now use the Fusion file API available in the live Lua runtime. The importer handles Resolve's extra table metadata. RotoMate watches for new clip handoffs while running and loads them automatically. The app also provides a Load Resolve Clip button. The CPU/MPS connected-component fallback uses OpenCV.

## Usage and scope

Run setup and the Resolve installer from the extracted package, restart Resolve, and open RotoMate once. Select the clip or place the playhead over it, then use the RotoMate Selected Clip script. After export, use RotoMate Import Latest Export to add the result to the Media Pool. Timeline placement remains manual.

Resolve scans the system-wide Fusion Scripts folder on this Mac. It did not list the copies installed in the user-level folder. The installer now writes to the system-wide Utility folder and requests administrator permission. After restart, both menu actions appeared and were exercised in the live Resolve project. The running-app handoff watcher was tested separately through the Qt event loop. Retimed, compound, multicam and variable-frame-rate footage can require a constant-frame-rate source copy. Synthetic tests do not establish matte quality on every real shot.

## Test files

- [Alpha movie](live-handoff-test/RotoMate-live-roundtrip.mov)
- [Export manifest](live-handoff-test/RotoMate-live-roundtrip.rotomate.json)
