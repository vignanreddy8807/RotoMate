# RotoMate 1.3 verification

Checked on macOS on 2026-12-28.

## Passed checks

- Matte cleanup: preserve detail, fill tiny holes, remove small specks, combined cleanup, 0–8 px feathering, and optional 0–2 px edge inset. The inset is disabled by default and can trim fine hair.
- SAM 2 tracking and three-frame exports to ProRes 4444 MOV with alpha, VP9 WebM with alpha, and H.264 MP4 composited onto black.
- SAM 2 point-only and box-only prompt paths in preview and multi-frame export.
- Qt mask preview, box drawing state, cleanup controls, and undo.
- Highest quality ProRes 4444 export after correcting its FFmpeg bitrate setting to the supported limit.
- Cancelled export leaves no output file.
- Resolve frame mapping, clip selection, and handoff JSON.
- Python compilation and installer shell syntax.
- Existing live Resolve checks confirmed menu visibility, selected-clip handoff, and Media Pool import on this Mac.

## Camera-footage benchmark

Downloaded the free Pexels park-walk clip (1080×1920, 29.97 fps; [source](https://www.pexels.com/video/a-woman-walking-in-a-park-5739890/)). Exported a 3.003-second, 90-frame section as Highest quality ProRes 4444 with alpha, a box prompt, four keep/remove points, and 6 px edge feathering. CPU render time was 117.0 seconds. FFprobe confirmed 1080×1920, 29.97 fps, 90 frames, and `yuva444p12le`. Visual inspection of the composite showed the 1 px edge still felt like a hard cutout, so the control was expanded to 0–8 px and the same shot was re-rendered at 6 px. The 6 px version softens the body contour while retaining the clothing and silhouette detail at the inspected frame. It can blur fine hair or fabric detail; 2–4 px is a more conservative starting point. The matte follows the head, wrap, torso, legs and shoes as the person recedes. This is one short-footage test, not a guarantee of perfect edges on every frame or source.

## Earlier generated-video benchmark

The earlier generated animation test showed why the box prompt helps. The five-second point-guided export fell from 17.7% to 4.2% coverage and mostly captured the face. A box-and-point guided 24-frame segment held 28.7%, 28.7%, and 22.6% coverage, capturing the hair, head, and torso more consistently. This remains one generated-clip test, not a universal quality guarantee.

## Limits and setup notes

- ProRes 4444 MOV is the recommended Resolve format. WebM alpha support varies by editor. MP4 has no alpha and uses a black background. Exports do not include audio.
- CPU speed in this benchmark was about 0.66 frames per second. Speed depends on hardware and available acceleration.
- The camera-footage render took 122.9 seconds for 90 frames on this CPU setup (about 0.73 frames per second).

## Additional running-footage benchmark

Downloaded the free Pexels clip [Woman Running Through Park on Sunny Day](https://www.pexels.com/video/woman-running-through-park-on-sunny-day-37330272/) (1920×1080, 60 fps, 5.367 seconds). Exported a 1.2-second, 72-frame section using a box prompt and 6 px feather as Highest quality ProRes 4444 with alpha. FFprobe confirmed 1920×1080, 60 fps, 72 frames, and `yuva444p12le`. The CPU render took about two minutes. The runner composites cleanly over a park background; visual review found a slight bright fringe around some hair strands and one tiny detached alpha fleck in an inspected frame. This is an additional short sample and does not guarantee clean edges on every frame or scene.

The MOV master and a compact park composite preview are available in the workspace test outputs. A second selected Pexels clip did not finish downloading during the browser session and was not rendered.
- The one-command installer passes shell syntax checks, but was not run end-to-end in this verification because it installs system-wide Resolve menu scripts and requests administrator access.
- WebM and MP4 import were not live-tested in Resolve. The live Resolve checks covered the ProRes workflow.
- SAM 2 emitted a warning because its optional native connected-component extension is unavailable in this environment. Tracking and all three format exports completed; RotoMate's cleanup uses OpenCV.

## 1.3 edge inset and gallery

Added an opt-in 0–2 px matte inset with live preview and export support. A synthetic matte check confirms that 1 px removes the boundary while leaving the interior intact; default settings leave the original matte unchanged. This tests the image operation, not an AI rerender of the runner footage. The inset is a fringe-reduction control with a detail tradeoff, not a guaranteed hair fix.

The [test gallery](docs/gallery/index.html) includes the existing runner and walker composite renders, still frames, export settings, and review notes. These are the same 1.2 ProRes alpha renders; the new inset has not been applied to those gallery exports. The app preview updates when cleanup, feather or inset is changed so users can compare before rendering.

Current verification after the 1.3 code change: synthetic MOV, WebM and MP4 exports passed; synthetic inset assertions passed; the asynchronous UI check passed for point and box prompts, cleanup preview and undo. The real-footage files shown in the gallery were rendered with 1.2 and feather only, so no claim is made that the 1.3 inset improves those footage edges.
