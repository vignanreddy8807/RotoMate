import argparse, errno, json, os, sys, shutil, subprocess, tempfile, threading, traceback, uuid
from fractions import Fraction
from pathlib import Path
import cv2
import numpy as np
import torch
from PySide6.QtCore import Qt, QObject, Signal, QThread
from PySide6.QtGui import QImage, QPixmap, QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, QPushButton, QFileDialog, QInputDialog,
    QHBoxLayout, QVBoxLayout, QMessageBox, QSlider, QProgressBar, QComboBox, QSpinBox, QCheckBox)

APP_DIR = Path(__file__).resolve().parent
SAM2_REPO = APP_DIR / "vendor" / "sam2"
CHECKPOINT = APP_DIR / "checkpoints" / "sam2.1_hiera_small.pt"
CONFIG = "sam2.1/sam2.1_hiera_s.yaml"


def get_device():
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def probe_frame_rate(video_path, fallback_fps):
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("FFprobe was not found. Install FFmpeg with `brew install ffmpeg`.")
    result = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=avg_frame_rate,r_frame_rate", "-of", "json", str(video_path)],
        capture_output=True, text=True,
    )
    if result.returncode:
        raise RuntimeError("FFprobe could not read the selected video:\n" + result.stderr[-2000:])
    try:
        stream = json.loads(result.stdout)["streams"][0]
        average = Fraction(stream["avg_frame_rate"]).limit_denominator(100000)
        nominal = Fraction(stream["r_frame_rate"]).limit_denominator(100000)
    except (KeyError, IndexError, ValueError, ZeroDivisionError) as exc:
        raise RuntimeError("FFprobe did not return a usable video frame rate.") from exc
    if average <= 0 or nominal <= 0:
        raise RuntimeError("The selected video has an invalid frame rate.")
    if average != nominal:
        raise RuntimeError(
            f"Variable-frame-rate media is not supported yet (average {average}, nominal {nominal}). "
            "Use a constant-frame-rate source or transcode a copy first."
        )
    if fallback_fps and abs(float(average) - float(fallback_fps)) > 0.05:
        raise RuntimeError(
            f"The video decoder reports {fallback_fps:.6f} fps but FFprobe reports {average}. "
            "RotoMate stopped to avoid shifting the selected source frames."
        )
    return average


EXPORT_FORMATS = {
    "mov": {"name": "ProRes 4444 MOV (transparent)", "alpha_codec": "ProRes 4444"},
    "webm": {"name": "VP9 WebM (transparent)", "alpha_codec": "VP9 alpha"},
    "mp4": {"name": "H.264 MP4 (black background)", "alpha_codec": "none (opaque MP4)"},
}

QUALITY_PRESETS = {
    "Faster": {"prores_bits": "4000", "vp9_crf": "30", "vp9_speed": "6", "x264_crf": "23", "x264_preset": "ultrafast"},
    "Balanced": {"prores_bits": "8000", "vp9_crf": "24", "vp9_speed": "4", "x264_crf": "18", "x264_preset": "veryfast"},
    "Highest quality": {"prores_bits": "8192", "vp9_crf": "18", "vp9_speed": "2", "x264_crf": "17", "x264_preset": "slow"},
}

CLEANUP_MODES = {
    "Preserve detail": "preserve",
    "Fill tiny holes": "fill_holes",
    "Remove small specks": "remove_specks",
    "Fill holes + remove specks": "balanced",
}


def clean_alpha_mask(mask, cleanup_mode="preserve", feather_px=0, edge_inset_px=0):
    alpha = np.squeeze(np.asarray(mask))
    if alpha.dtype != np.uint8:
        alpha = (alpha > 0).astype(np.uint8) * 255
    elif alpha.max(initial=0) <= 1:
        alpha = alpha * 255
    alpha = np.ascontiguousarray(alpha, dtype=np.uint8)
    binary = np.where(alpha >= 128, 255, 0).astype(np.uint8)
    if cleanup_mode in ("fill_holes", "balanced"):
        kernel_size = 5 if cleanup_mode == "balanced" else 3
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    if cleanup_mode in ("remove_specks", "balanced"):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if count > 1:
            minimum_area = max(4, int(binary.size * 0.00003))
            kept_labels = [label for label in range(1, count) if stats[label, cv2.CC_STAT_AREA] >= minimum_area]
            if not kept_labels:
                kept_labels = [1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
            kept = np.zeros_like(binary)
            for label in kept_labels:
                kept[labels == label] = 255
            binary = kept
    edge_inset_px = max(0, min(2, int(edge_inset_px)))
    if edge_inset_px:
        size = edge_inset_px * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        binary = cv2.erode(binary, kernel, iterations=1)
    feather_px = max(0, min(8, int(feather_px)))
    if feather_px:
        sigma = max(0.5, feather_px / 2.0)
        binary = cv2.GaussianBlur(binary, (0, 0), sigmaX=sigma, sigmaY=sigma,
                                  borderType=cv2.BORDER_REPLICATE)
    return binary


def has_usable_h264_videotoolbox(ffmpeg):
    try:
        result = subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
             "color=c=black:s=16x16:r=1", "-frames:v", "1", "-c:v", "h264_videotoolbox",
             "-f", "null", "-"], capture_output=True, timeout=8,
        )
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def publish_completed_export(handoff, output_path, fps, export_format, cleanup_mode="preserve", feather_px=0, box_prompt=None, edge_inset_px=0):
    output = Path(output_path).resolve()
    record = {
        "schema_version": 1,
        "status": "completed",
        "job_id": handoff.get("job_id", ""),
        "clip_name": handoff.get("clip_name", ""),
        "source_path": handoff.get("media_path", ""),
        "source_start_frame": handoff.get("source_start_frame"),
        "source_end_frame_inclusive": handoff.get("source_end_frame_inclusive"),
        "source_frame_count": handoff.get("source_frame_count"),
        "frame_rate": str(fps),
        "export_format": export_format,
        "alpha_codec": EXPORT_FORMATS[export_format]["alpha_codec"],
        "mask_cleanup": cleanup_mode,
        "edge_feather_px": int(feather_px),
        "edge_inset_px": int(edge_inset_px),
        "seed_box_prompt": None if box_prompt is None else [int(v) for v in box_prompt],
        "output_path": str(output),
    }
    manifest = output.with_suffix(".rotomate.json")
    latest = Path.home() / "Movies" / "RotoMate" / "Exports" / "latest.json"
    latest.parent.mkdir(parents=True, exist_ok=True)
    for target in (manifest, latest):
        temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        os.replace(temporary, target)
    latest_path = latest.with_suffix(".txt")
    temporary = latest_path.with_name(latest_path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(str(output) + "\n", encoding="utf-8")
    os.replace(temporary, latest_path)
    return manifest


class FrameCanvas(QLabel):
    clicked = Signal(int, int, bool)
    box_selected = Signal(int, int, int, int)
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(640, 360)
        self.setStyleSheet("background:#202020;color:#ddd;border:1px solid #555")
        self.frame = None; self.mask = None; self.scale = 1.0; self.ox = self.oy = 0
        self.positive = []; self.negative = []; self.box = None; self.box_mode = False
        self.drag_start = None; self.drag_end = None; self.overlay = True

    def set_content(self, frame, mask=None):
        self.frame, self.mask = frame, mask
        self.render()

    def render(self):
        if self.frame is None:
            self.setText("Open a video to begin"); return
        view = self.frame.copy()
        if self.mask is not None and self.overlay:
            matte = np.clip(self.mask.astype(np.float32) / 255.0, 0.0, 1.0)
            blend = (matte * 0.32)[:, :, None]
            color = np.empty_like(view); color[:] = (70, 210, 80)
            view = np.clip(view.astype(np.float32) * (1.0 - blend) + color * blend, 0, 255).astype(np.uint8)
            m = (matte >= 0.5).astype(np.uint8)
            contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(view, contours, -1, (100, 255, 120), 2)
        for x,y in self.positive: cv2.circle(view, (x,y), 7, (0,255,0), -1)
        for x,y in self.negative: cv2.circle(view, (x,y), 7, (0,0,255), -1)
        active_box = self.drag_end if self.drag_start is not None else self.box
        if active_box is not None:
            x1,y1,x2,y2 = active_box
            cv2.rectangle(view, (x1,y1), (x2,y2), (255,180,30), 3)
        rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB); h,w,ch = rgb.shape
        qimg = QImage(rgb.data,w,h,ch*w,QImage.Format.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg).scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.scale = min(self.width()/w, self.height()/h)
        self.ox = (self.width()-int(w*self.scale))//2; self.oy = (self.height()-int(h*self.scale))//2
        self.setPixmap(pix)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.frame is not None: self.render()

    def mousePressEvent(self, e):
        if self.frame is None or e.button() not in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton): return
        point = self._frame_point(e.position().x(), e.position().y())
        if point is None: return
        if self.box_mode and e.button() == Qt.MouseButton.LeftButton:
            self.drag_start = point; self.drag_end = point; self.render(); return
        self.clicked.emit(point[0],point[1],e.button() == Qt.MouseButton.LeftButton)

    def _frame_point(self, x, y):
        h,w = self.frame.shape[:2]
        px = int((x-self.ox)/self.scale); py = int((y-self.oy)/self.scale)
        return (max(0,min(w-1,px)),max(0,min(h-1,py))) if 0 <= px < w and 0 <= py < h else None

    def mouseMoveEvent(self, e):
        if self.drag_start is not None:
            self.drag_end = self._frame_point(e.position().x(), e.position().y()) or self.drag_end
            self.render()

    def mouseReleaseEvent(self, e):
        if self.drag_start is None or e.button() != Qt.MouseButton.LeftButton: return
        end = self._frame_point(e.position().x(), e.position().y()) or self.drag_end
        start = self.drag_start
        self.drag_start = self.drag_end = None
        if end and abs(end[0]-start[0]) >= 4 and abs(end[1]-start[1]) >= 4:
            self.box_selected.emit(min(start[0],end[0]),min(start[1],end[1]),max(start[0],end[0]),max(start[1],end[1]))
        self.render()


class ExportCancelled(Exception):
    pass


class MaskWorker(QObject):
    done = Signal(int, object)
    failed = Signal(str)

    def __init__(self, frame, positive, negative, index, box=None):
        super().__init__()
        self.frame = frame.copy()
        self.positive = list(positive)
        self.negative = list(negative)
        self.box = None if box is None else list(box)
        self.index = index

    def run(self):
        try:
            sys.path.insert(0, str(SAM2_REPO))
            from hydra import initialize_config_dir
            from hydra.core.global_hydra import GlobalHydra
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            if GlobalHydra.instance().is_initialized():
                GlobalHydra.instance().clear()
            with initialize_config_dir(config_dir=str(SAM2_REPO / "sam2" / "configs"), version_base=None):
                model = build_sam2(CONFIG, str(CHECKPOINT), device=get_device())
            predictor = SAM2ImagePredictor(model)
            with torch.inference_mode():
                predictor.set_image(cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB))
                points = np.asarray(self.positive + self.negative, dtype=np.float32).reshape(-1,2)
                labels = np.array([1]*len(self.positive) + [0]*len(self.negative), dtype=np.int32)
                kwargs = {"point_coords": points, "point_labels": labels, "multimask_output": True}
                if self.box is not None: kwargs["box"] = np.asarray(self.box,dtype=np.float32)
                masks, scores, _ = predictor.predict(**kwargs)
            self.done.emit(self.index, masks[int(np.argmax(scores))].astype(np.uint8)*255)
        except Exception as exc:
            self.failed.emit(str(exc))


class Worker(QObject):
    progress = Signal(int, str)
    done = Signal(str)
    failed = Signal(str)
    cancelled = Signal()
    def __init__(self, video_path, out_path, range_start, range_end, seed_frame, positive, negative,
                 corrections, preview_seconds, fps, fps_fraction, export_format="mov", quality="Balanced",
                 cleanup_mode="preserve", feather_px=0, seed_box=None, edge_inset_px=0):
        super().__init__()
        self.video_path=video_path; self.out_path=out_path
        self.range_start=int(range_start); self.range_end=int(range_end); self.seed_frame=int(seed_frame)
        self.positive=positive; self.negative=negative; self.corrections=corrections; self.seed_box=seed_box
        self.preview_seconds=preview_seconds; self.fps=fps; self.fps_fraction=fps_fraction
        self.export_format=export_format; self.quality=quality
        self.cleanup_mode=cleanup_mode; self.feather_px=max(0,min(8,int(feather_px)))
        self.edge_inset_px=max(0,min(2,int(edge_inset_px)))
        self.cancel_event = threading.Event()

    def cancel(self):
        self.cancel_event.set()

    def check_cancelled(self):
        if self.cancel_event.is_set():
            raise ExportCancelled()

    def run(self):
        temp_root = None
        partial_output = None
        try:
            self.check_cancelled()
            if not SAM2_REPO.exists():
                raise RuntimeError(f"SAM 2 source folder not found: {SAM2_REPO}\nRun setup_macos.sh first.")
            if not CHECKPOINT.exists():
                raise RuntimeError(f"SAM 2 checkpoint not found: {CHECKPOINT}\nRun setup_macos.sh first.")
            # Put official SAM 2 repo first on import path to ensure its config directory resolves.
            sys.path.insert(0, str(SAM2_REPO))
            from sam2.build_sam import build_sam2_video_predictor
            device = get_device()
            from hydra import initialize_config_dir
            from hydra.core.global_hydra import GlobalHydra
            if GlobalHydra.instance().is_initialized():
                GlobalHydra.instance().clear()
            with initialize_config_dir(
                config_dir=str(SAM2_REPO / "sam2" / "configs"),
                version_base=None,
            ):
                predictor = build_sam2_video_predictor(CONFIG, str(CHECKPOINT), device=device)
            temp_root = Path(tempfile.mkdtemp(prefix="rotomate_sam2_"))
            frames_dir = temp_root / "frames"; frames_dir.mkdir()
            if self.range_start < 0 or self.range_end < self.range_start:
                raise RuntimeError("Resolve supplied an invalid source in/out range.")
            cap = cv2.VideoCapture(self.video_path)
            cap.set(cv2.CAP_PROP_POS_FRAMES, self.range_start)
            max_frames = self.range_end-self.range_start+1
            if self.preview_seconds > 0:
                max_frames = min(max_frames, max(1, int(self.preview_seconds*self.fps)))
            seed_local = self.seed_frame-self.range_start
            if seed_local < 0 or seed_local >= max_frames:
                raise RuntimeError("The seed frame is outside the selected source in/out range.")
            # SAM2 video predictor takes an ordered image-frame directory. Store JPEGs to limit disk use.
            for i in range(max_frames):
                self.check_cancelled()
                ok, frame = cap.read()
                if not ok: break
                if not cv2.imwrite(str(frames_dir/f"{i:06d}.jpg"), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                    raise RuntimeError("Could not write a temporary video frame. Check free disk space.")
                if i % 20 == 0: self.progress.emit(int(10*i/max(1,max_frames)), f"Preparing frames {i+1}/{max_frames}…")
            cap.release()
            nframes = len(list(frames_dir.glob("*.jpg")))
            if nframes != max_frames:
                raise RuntimeError(f"Expected {max_frames} frames within the selected source in/out, decoded {nframes}.")
            self.progress.emit(12, f"Loading SAM 2 on {device.upper()} and initializing video…")
            state = predictor.init_state(video_path=str(frames_dir), offload_video_to_cpu=(device == "mps"))
            if not self.positive and self.seed_box is None:
                raise RuntimeError("Add a foreground point or draw a subject box before tracking.")
            points = np.asarray(self.positive+self.negative, dtype=np.float32).reshape(-1,2)
            labels = np.array([1]*len(self.positive)+[0]*len(self.negative), dtype=np.int32)
            with torch.inference_mode():
                _, obj_ids, masks = predictor.add_new_points_or_box(
                    inference_state=state, frame_idx=seed_local, obj_id=1, points=points, labels=labels,
                    box=None if self.seed_box is None else np.asarray(self.seed_box,dtype=np.float32))
                masks_dir = temp_root / "masks"
                masks_dir.mkdir()
                def save_mask(index, value):
                    np.save(masks_dir / f"{index:06d}.npy", value, allow_pickle=False)
                save_mask(seed_local, self._pick_mask(masks, obj_ids, 1))
                correction_local = {idx-self.range_start: data for idx,data in self.corrections.items()
                                    if self.range_start <= idx <= self.range_start+nframes-1 and idx != self.seed_frame}
                tracked = 0
                # Track from the prompt in both directions so the rendered movie covers the full Resolve source range.
                for reverse in (False, True):
                    for frame_idx, obj_ids, masks in predictor.propagate_in_video(
                            state, start_frame_idx=seed_local, reverse=reverse):
                        self.check_cancelled()
                        if frame_idx == seed_local:
                            continue
                        if frame_idx in correction_local:
                            correction = correction_local[frame_idx]
                            if len(correction) == 3: pos, neg, box = correction
                            else: pos, neg = correction; box = None
                            pts = np.asarray(pos+neg, dtype=np.float32).reshape(-1,2)
                            lbs = np.array([1]*len(pos)+[0]*len(neg), dtype=np.int32)
                            if len(pts):
                                _, obj_ids2, masks2 = predictor.add_new_points_or_box(
                                    inference_state=state, frame_idx=frame_idx, obj_id=1, points=pts, labels=lbs,
                                    box=None if box is None else np.asarray(box,dtype=np.float32))
                                save_mask(frame_idx, self._pick_mask(masks2,obj_ids2,1))
                            else:
                                save_mask(frame_idx, self._pick_mask(masks,obj_ids,1))
                        else:
                            save_mask(frame_idx, self._pick_mask(masks,obj_ids,1))
                        tracked += 1
                        if tracked % 5 == 0:
                            self.progress.emit(15+int(70*tracked/max(1,nframes-1)), f"SAM 2 tracking {tracked}/{nframes-1} frames…")
            mask_count = len(list(masks_dir.glob("*.npy")))
            if mask_count != nframes:
                missing = nframes-mask_count
                raise RuntimeError(f"SAM 2 returned no mask for {missing} frame(s) in the selected range.")
            # Stream source pixels and tracked alpha directly to FFmpeg. This avoids
            # writing and rereading a large intermediate PNG sequence.
            cap = cv2.VideoCapture(self.video_path); cap.set(cv2.CAP_PROP_POS_FRAMES, self.range_start)
            first_ok, first_frame = cap.read()
            if not first_ok:
                cap.release()
                raise RuntimeError("Could not read the first frame for export.")
            height, width = first_frame.shape[:2]
            cap.set(cv2.CAP_PROP_POS_FRAMES, self.range_start)
            written_frames = 0
            ffmpeg = shutil.which("ffmpeg")
            if not ffmpeg: raise RuntimeError("FFmpeg was not found. Install with `brew install ffmpeg` and restart RotoMate.")
            Path(self.out_path).parent.mkdir(parents=True, exist_ok=True)
            if Path(self.out_path).exists():
                raise RuntimeError(f"The output file already exists; choose a new name to protect it:\n{self.out_path}")
            output_path = Path(self.out_path)
            partial_output = output_path.with_name("." + output_path.stem + "." + uuid.uuid4().hex + output_path.suffix)
            cmd=[ffmpeg,"-hide_banner","-loglevel","error","-y","-f","rawvideo","-pixel_format","bgra",
                 "-video_size",f"{width}x{height}","-framerate",str(self.fps_fraction),"-i","pipe:0","-an"]
            quality = QUALITY_PRESETS[self.quality]
            if self.export_format == "mov":
                cmd += ["-c:v","prores_ks","-profile:v","4","-bits_per_mb",quality["prores_bits"],
                        "-vendor","apl0","-pix_fmt","yuva444p10le"]
            elif self.export_format == "webm":
                cmd += ["-c:v","libvpx-vp9","-deadline","good","-cpu-used",quality["vp9_speed"],
                        "-row-mt","1","-threads","0","-crf",quality["vp9_crf"],"-b:v","0",
                        "-auto-alt-ref","0","-pix_fmt","yuva420p"]
            elif self.export_format == "mp4":
                if has_usable_h264_videotoolbox(ffmpeg):
                    cmd += ["-c:v","h264_videotoolbox","-allow_sw","1","-b:v","16M"]
                else:
                    cmd += ["-c:v","libx264","-preset",quality["x264_preset"],"-crf",quality["x264_crf"]]
                cmd += ["-pix_fmt","yuv420p","-movflags","+faststart"]
            else:
                cap.release()
                raise RuntimeError(f"Unsupported export format: {self.export_format}")
            cmd.append(str(partial_output))
            with tempfile.TemporaryFile(mode="w+b") as log:
                process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)
                try:
                    for i in range(nframes):
                        self.check_cancelled()
                        ok, frame = cap.read()
                        if not ok: break
                        mask = np.load(masks_dir / f"{i:06d}.npy", allow_pickle=False)
                        mask = np.squeeze(mask)
                        if mask.dtype != np.uint8:
                            mask = (mask > 0).astype(np.uint8)*255
                        if mask.max() <= 1: mask = mask*255
                        alpha = cv2.resize(mask, (width,height), interpolation=cv2.INTER_NEAREST)
                        alpha = clean_alpha_mask(alpha, self.cleanup_mode, self.feather_px, self.edge_inset_px)
                        bgra = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)
                        bgra[:,:,3] = alpha
                        if self.export_format == "mp4":
                            # H.264 has no alpha channel, so composite onto black.
                            bgra[:,:,:3] = (bgra[:,:,:3].astype(np.uint16) * alpha[:,:,None] // 255).astype(np.uint8)
                        process.stdin.write(bgra.tobytes())
                        written_frames += 1
                        if i % 5 == 0:
                            self.progress.emit(85+int(14*i/max(1,nframes)), f"Encoding {self.export_format.upper()} {i+1}/{nframes}…")
                    process.stdin.close()
                except BrokenPipeError as exc:
                    if process.poll() is None:
                        process.wait()
                    log.seek(0)
                    detail = log.read().decode(errors="replace")[-3000:]
                    raise RuntimeError("FFmpeg stopped while receiving export frames:\n" + detail) from exc
                except BaseException:
                    if process.poll() is None:
                        process.terminate()
                    process.wait()
                    raise
                finally:
                    cap.release()
                if written_frames != nframes:
                    process.terminate() if process.poll() is None else None
                    process.wait()
                    raise RuntimeError(f"Expected {nframes} output frames, decoded {written_frames} during export.")
                while process.poll() is None:
                    if self.cancel_event.wait(0.2):
                        process.terminate()
                        process.wait()
                        raise ExportCancelled()
                if process.returncode:
                    log.seek(0)
                    raise RuntimeError("FFmpeg encoding failed:\n" + log.read().decode(errors="replace")[-3000:])
            self.check_cancelled()
            # Link without replacing an existing destination.
            try:
                os.link(partial_output, self.out_path)
            except OSError as exc:
                if exc.errno not in (errno.EPERM, errno.EXDEV, errno.ENOTSUP, errno.EOPNOTSUPP):
                    raise
                created = False
                try:
                    with open(self.out_path, "xb") as destination:
                        created = True
                        with partial_output.open("rb") as source:
                            while chunk := source.read(8 * 1024 * 1024):
                                self.check_cancelled()
                                destination.write(chunk)
                except BaseException:
                    if created:
                        Path(self.out_path).unlink(missing_ok=True)
                    raise
            partial_output.unlink()
            partial_output = None
            self.progress.emit(100,"Export complete.")
            self.done.emit(self.out_path)
        except ExportCancelled:
            self.cancelled.emit()
        except Exception:
            self.failed.emit(traceback.format_exc())
        finally:
            if partial_output:
                partial_output.unlink(missing_ok=True)
            if temp_root: shutil.rmtree(temp_root, ignore_errors=True)

    @staticmethod
    def _pick_mask(masks, obj_ids, target_id):
        arr = masks.detach().float().cpu().numpy() if hasattr(masks,"detach") else np.asarray(masks)
        ids = list(obj_ids.detach().cpu().numpy()) if hasattr(obj_ids,"detach") else list(obj_ids)
        try: i = ids.index(target_id)
        except ValueError: i = 0
        m = np.squeeze(arr[i])
        if m.dtype != np.uint8: m = (m > 0).astype(np.uint8)*255
        elif m.max() <= 1: m = m*255
        return m.astype(np.uint8)


class RotoMate(QMainWindow):
    def __init__(self, handoff=None):
        super().__init__(); self.setWindowTitle("RotoMate — SAM 2 AI Rotoscoping"); self.resize(1200,820)
        self.path=None; self.cap=None; self.count=0; self.index=0; self.frame=None; self.mask=None
        self.handoff=handoff; self.clip_source_in=0; self.clip_source_out=None
        self.default_output_path=None; self.source_fps=None; self.source_fps_fraction=None
        self.last_export_cleanup="preserve"; self.last_export_feather=0; self.last_export_inset=0
        self.last_export_box=None
        self.positive=[]; self.negative=[]; self.box=None; self.corrections={}; self.worker_thread=None; self.worker=None
        self.undo_stack=[]
        self.busy=False; self.close_pending=False; self.task_kind=None
        self._build_ui()
        if self.handoff:
            self.open_handoff()

    def _build_ui(self):
        root=QWidget(); self.setCentralWidget(root); main=QVBoxLayout(root); bar=QHBoxLayout()
        undo_sequence=QKeySequence(QKeySequence.StandardKey.Undo)
        undo_label=undo_sequence.toString(QKeySequence.SequenceFormat.NativeText)
        self.undo_button=QPushButton(f"Undo ({undo_label})")
        self.undo_button.setToolTip("Undo the last point or edit")
        self.undo_button.setEnabled(False)
        self.undo_button.clicked.connect(self.undo_last_action)
        self.undo_shortcut=QShortcut(undo_sequence,self)
        self.undo_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self.undo_shortcut.activated.connect(self.undo_last_action)
        bar.addWidget(self.undo_button)
        for label,fn in [("Open Video",self.open_video),("Create / Update AI Mask",self.make_mask),
                         ("Save Correction",self.save_correction),("AI Track + Export",self.export),
                         ("Reset Points",self.reset_points),("Toggle Overlay",self.toggle_overlay)]:
            b=QPushButton(label); b.clicked.connect(fn); bar.addWidget(b)
        bar.addWidget(QLabel("Quality"))
        self.quality_combo=QComboBox()
        self.quality_combo.addItems(list(QUALITY_PRESETS))
        self.quality_combo.setCurrentText("Balanced")
        self.quality_combo.setToolTip("Faster uses smaller files and quicker encoding; Highest quality uses more processing and storage.")
        bar.addWidget(self.quality_combo)
        self.cancel_button=QPushButton("Cancel task")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel_task)
        bar.addWidget(self.cancel_button)
        main.addLayout(bar)
        matte_row=QHBoxLayout()
        matte_row.addWidget(QLabel("Matte cleanup"))
        self.cleanup_combo=QComboBox()
        self.cleanup_combo.addItems(list(CLEANUP_MODES))
        self.cleanup_combo.setCurrentText("Preserve detail")
        self.cleanup_combo.setToolTip("Fill tiny holes or remove isolated mask specks. Preserve detail keeps the AI mask unchanged.")
        matte_row.addWidget(self.cleanup_combo)
        matte_row.addWidget(QLabel("Edge feather"))
        self.feather_spin=QSpinBox()
        self.feather_spin.setRange(0,8)
        self.feather_spin.setSuffix(" px")
        self.feather_spin.setToolTip("Soften the matte edge by up to 8 pixels. Start around 2–4 px; higher values soften more.")
        matte_row.addWidget(self.feather_spin)
        matte_row.addWidget(QLabel("Edge inset"))
        self.inset_spin=QSpinBox(); self.inset_spin.setRange(0,2); self.inset_spin.setSuffix(" px")
        self.inset_spin.setToolTip("Shrink the matte edge slightly to reduce bright background fringes. Start at 0; 1–2 px can remove fine hair detail.")
        matte_row.addWidget(self.inset_spin)
        self.cleanup_combo.currentIndexChanged.connect(self._refresh_cleanup_preview)
        self.feather_spin.valueChanged.connect(self._refresh_cleanup_preview)
        self.inset_spin.valueChanged.connect(self._refresh_cleanup_preview)
        matte_row.addStretch(1)
        main.addLayout(matte_row)
        self.canvas=FrameCanvas(); self.canvas.clicked.connect(self.add_point); self.canvas.box_selected.connect(self.add_box); main.addWidget(self.canvas,stretch=1)
        self.box_mode=QCheckBox("Draw subject box")
        self.box_mode.setToolTip("Drag a rectangle around the subject. You can still add keep/remove points afterward.")
        self.box_mode.toggled.connect(self.set_box_mode)
        matte_row.addWidget(self.box_mode)
        row=QHBoxLayout(); self.frame_label=QLabel("Frame: —"); self.slider=QSlider(Qt.Orientation.Horizontal)
        self.slider.setMinimum(0); self.slider.setMaximum(0); self.slider.valueChanged.connect(self.seek)
        row.addWidget(self.frame_label); row.addWidget(self.slider,stretch=1); main.addLayout(row)
        self.progress=QProgressBar(); self.progress.setRange(0,100); self.progress.setValue(0); main.addWidget(self.progress)
        self.status=QLabel("SAM 2 segmentation. Use points or draw a subject box; right-click marks areas to remove.")
        self.status.setWordWrap(True); main.addWidget(self.status)
        self.statusBar().showMessage("Ready. SAM 2 weights must be installed first.")

    @staticmethod
    def _copy_correction(correction):
        if correction is None:
            return None
        mask=correction.get("mask")
        return {
            "mask": None if mask is None else mask.copy(),
            "positive": list(correction.get("positive", [])),
            "negative": list(correction.get("negative", [])),
            "box": None if correction.get("box") is None else list(correction["box"]),
        }

    def _push_undo_state(self):
        if self.frame is None:
            return
        correction=self._copy_correction(self.corrections.get(self.index))
        self.undo_stack.append({
            "index": self.index,
            "positive": list(self.positive),
            "negative": list(self.negative),
            "box": None if self.box is None else list(self.box),
            "mask": None if self.mask is None else self.mask.copy(),
            "correction": correction,
        })
        if len(self.undo_stack)>100:
            del self.undo_stack[0]
        self._refresh_undo_button()

    def _refresh_undo_button(self):
        if hasattr(self,"undo_button"):
            self.undo_button.setEnabled(bool(self.undo_stack))

    def _refresh_cleanup_preview(self):
        if self.frame is None:
            return
        preview_mask = None
        if self.mask is not None:
            mode = CLEANUP_MODES[self.cleanup_combo.currentText()]
            preview_mask = clean_alpha_mask(self.mask, mode, self.feather_spin.value(), self.inset_spin.value())
        self.canvas.set_content(self.frame, preview_mask)

    def undo_last_action(self):
        if not self.undo_stack:
            return
        state=self.undo_stack.pop()
        target_index=state["index"]
        if self.path and target_index!=self.index:
            self.slider.setValue(target_index)
            if self.index!=target_index:
                self.read_frame(target_index)
        self.index=target_index
        self.positive=list(state["positive"])
        self.negative=list(state["negative"])
        self.box=None if state.get("box") is None else list(state["box"])
        self.mask=None if state["mask"] is None else state["mask"].copy()
        if state["correction"] is None:
            self.corrections.pop(target_index,None)
        else:
            self.corrections[target_index]=self._copy_correction(state["correction"])
        self.canvas.positive=self.positive
        self.canvas.negative=self.negative
        self.canvas.box=self.box
        if self.frame is not None:
            self._refresh_cleanup_preview()
        self.frame_label.setText(f"Frame: {self.index+1}/{self.count}")
        self.status.setText(f"Undid the last edit on frame {self.index+1}.")
        self._refresh_undo_button()

    def open_video(self):
        p,_=QFileDialog.getOpenFileName(self,"Open video","","Video (*.mp4 *.mov *.m4v *.avi *.mkv);;All files (*)")
        if not p:return
        self.undo_stack.clear();self._refresh_undo_button()
        self.handoff=None;self.default_output_path=None
        self.clip_source_in=0;self.clip_source_out=None
        self.load_video(p)

    def open_handoff(self):
        try:
            data=self.handoff
            required=("media_path","source_start_frame","source_end_frame_inclusive","source_frame_count","source_fps_float")
            if any(key not in data for key in required):
                raise RuntimeError("The Resolve handoff is missing source path or frame-range information.")
            self.clip_source_in=int(data["source_start_frame"])
            self.clip_source_out=int(data["source_end_frame_inclusive"])
            if self.clip_source_out-self.clip_source_in+1 != int(data["source_frame_count"]):
                raise RuntimeError("The Resolve handoff frame count does not match its source in/out range.")
            self.default_output_path=data.get("default_output_path")
            self.load_video(data["media_path"])
        except Exception as e:
            QMessageBox.critical(self,"Resolve handoff failed",str(e))

    def load_video(self,p):
        cap=cv2.VideoCapture(p)
        if not cap.isOpened(): QMessageBox.critical(self,"Video error","OpenCV could not read this video.");return
        if self.cap:self.cap.release()
        self.undo_stack.clear();self._refresh_undo_button()
        self.path=None;self.frame=None;self.count=0
        self.cap=cap;self.path=p;self.count=max(1,int(cap.get(cv2.CAP_PROP_FRAME_COUNT)));self.corrections={}
        self.clip_source_in=max(0,int(self.clip_source_in))
        self.clip_source_out=self.count-1 if self.clip_source_out is None else int(self.clip_source_out)
        if self.clip_source_out >= self.count or self.clip_source_out < self.clip_source_in:
            self.cap.release();self.cap=None
            QMessageBox.critical(self,"Source range error",f"Resolve selected frames {self.clip_source_in}–{self.clip_source_out}, but the source contains {self.count} frames.")
            return
        try:
            detected=probe_frame_rate(p,cap.get(cv2.CAP_PROP_FPS))
        except Exception as e:
            self.cap.release();self.cap=None
            QMessageBox.critical(self,"Frame rate check failed",str(e));return
        if self.handoff and abs(float(detected)-float(self.handoff["source_fps_float"])) > 0.05:
            self.cap.release();self.cap=None
            QMessageBox.critical(self,"Frame rate mismatch",f"Resolve reports {self.handoff['source_fps']} fps, while FFprobe reports {detected}. The clip was not opened.")
            return
        self.source_fps_fraction=detected;self.source_fps=float(detected)
        self.slider.blockSignals(True);self.slider.setMinimum(self.clip_source_in);self.slider.setMaximum(self.clip_source_out);self.slider.setValue(self.clip_source_in);self.slider.blockSignals(False)
        self.read_frame(self.clip_source_in)
        if self.handoff:
            self.status.setText(f"Resolve clip range: source frames {self.clip_source_in}–{self.clip_source_out} ({self.clip_source_out-self.clip_source_in+1} frames) at {detected} fps. Add points, then export the full selected range.")

    def read_frame(self,i):
        if not self.path:return
        if i < self.clip_source_in or i > self.clip_source_out:return
        c=cv2.VideoCapture(self.path);c.set(cv2.CAP_PROP_POS_FRAMES,int(i));ok,f=c.read();c.release()
        if not ok:return
        self.index=int(i);self.frame=f;self.mask=None;self.positive=[];self.negative=[];self.box=None
        if i in self.corrections:
            self.mask=self.corrections[i]["mask"].copy();self.positive=self.corrections[i]["positive"][:];self.negative=self.corrections[i]["negative"][:]
            self.box=self.corrections[i].get("box")
        self.canvas.positive=self.positive;self.canvas.negative=self.negative;self.canvas.box=self.box;self._refresh_cleanup_preview()
        self.frame_label.setText(f"Frame: {i+1}/{self.count}");self.status.setText("Left-click subject = foreground; right-click background = exclusion. Add several points if needed.")

    def seek(self,v):
        if self.path and v!=self.index:self.read_frame(v)

    def add_point(self,x,y,pos):
        if self.busy:return
        self._push_undo_state()
        (self.positive if pos else self.negative).append((x,y));self.canvas.positive=self.positive;self.canvas.negative=self.negative
        self._refresh_cleanup_preview()

    def set_box_mode(self, enabled):
        self.canvas.box_mode=bool(enabled)
        self.canvas.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)
        self.status.setText("Drag a rectangle around the subject. Add green keep and red remove points afterward." if enabled
                            else "Left-click subject = foreground; right-click background = exclusion.")

    def add_box(self,x1,y1,x2,y2):
        if self.busy:return
        self._push_undo_state()
        self.box=[int(x1),int(y1),int(x2),int(y2)]
        self.canvas.box=self.box
        self._refresh_cleanup_preview()
        self.status.setText("Subject box set. Add foreground/background points if needed, then create the mask.")

    def set_busy(self, busy, kind=None):
        self.busy=busy
        self.task_kind=kind if busy else None
        for button in self.findChildren(QPushButton):
            if button is not self.cancel_button:
                button.setEnabled(not busy)
        self.undo_button.setEnabled(not busy and bool(self.undo_stack))
        self.slider.setEnabled(not busy)
        self.canvas.setEnabled(not busy)
        self.box_mode.setEnabled(not busy)
        self.quality_combo.setEnabled(not busy)
        self.cleanup_combo.setEnabled(not busy)
        self.feather_spin.setEnabled(not busy)
        self.inset_spin.setEnabled(not busy)
        self.cancel_button.setEnabled(busy and kind == "export")

    def start_task(self, worker, kind):
        self.set_busy(True, kind)
        self.worker=worker
        self.worker_thread=QThread()
        worker.moveToThread(self.worker_thread)
        self.worker_thread.started.connect(worker.run)
        worker.failed.connect(self.on_failed)
        worker.failed.connect(self.worker_thread.quit)
        worker.done.connect(self.worker_thread.quit)
        self.worker_thread.finished.connect(worker.deleteLater)
        self.worker_thread.finished.connect(self.task_finished)
        self.worker_thread.finished.connect(self.worker_thread.deleteLater)
        self.worker_thread.start()

    def task_finished(self):
        self.worker=None
        self.worker_thread=None
        self.set_busy(False)
        if self.close_pending:
            self.close()

    def cancel_task(self):
        if self.busy and self.task_kind == "export" and self.worker:
            self.worker.cancel()
            self.cancel_button.setEnabled(False)
            self.status.setText("Cancelling export…")

    def make_mask(self):
        if self.busy:return
        if self.frame is None: QMessageBox.information(self,"Open video","Open a video first.");return
        if not self.positive and self.box is None: QMessageBox.information(self,"Select subject","Add a foreground point or draw a subject box first.");return
        worker=MaskWorker(self.frame,self.positive,self.negative,self.index,self.box)
        worker.done.connect(self.mask_ready)
        self.status.setText("Creating AI mask. The first run may take longer.")
        self.start_task(worker,"mask")

    def mask_ready(self,index,mask):
        if index != self.index:return
        self._push_undo_state()
        self.mask=mask
        self.corrections[index]={"mask":mask.copy(),"positive":self.positive[:],"negative":self.negative[:],"box":None if self.box is None else self.box[:]}
        self._refresh_cleanup_preview()
        self.status.setText("AI mask created. Add more points to refine it or start tracking.")

    def save_correction(self):
        if self.mask is None:
            QMessageBox.information(self,"Create mask first","Click Create / Update AI Mask on this frame first.");return
        self._push_undo_state()
        self.corrections[self.index]={"mask":self.mask.copy(),"positive":self.positive[:],"negative":self.negative[:],"box":None if self.box is None else self.box[:]}
        self.status.setText(f"Saved correction at frame {self.index+1}. Corrections: {len(self.corrections)}")

    def reset_points(self):
        if not self.positive and not self.negative and self.box is None and self.mask is None and self.index not in self.corrections:
            return
        self._push_undo_state()
        self.positive=[];self.negative=[];self.box=None;self.mask=None;self.canvas.positive=[];self.canvas.negative=[];self.canvas.box=None
        self.corrections.pop(self.index,None)
        if self.frame is not None:self.canvas.set_content(self.frame,None)
        self.status.setText("Points, mask, and saved correction cleared on this frame.")

    def toggle_overlay(self):
        self.canvas.overlay=not self.canvas.overlay
        if self.frame is not None:self._refresh_cleanup_preview()

    def export(self):
        if self.busy:return
        if not self.path or self.frame is None: QMessageBox.information(self,"Open video","Open a video first.");return
        if not self.positive and self.box is None: QMessageBox.information(self,"Select subject","Add a foreground point or draw a subject box before tracking.");return
        seconds=0
        if not self.handoff:
            seconds,ok=QInputDialog.getInt(self,"Export length","Enter 5 for a quick preview, or 0 for the selected source range.",5,0,3600,1)
            if not ok:return
        range_start=self.index if not self.handoff and seconds > 0 else self.clip_source_in
        range_end=self.clip_source_out
        if not self.handoff and seconds > 0:
            range_end=min(range_end,range_start+max(1,int(seconds*self.source_fps))-1)
        suggested=str(self.default_output_path or "rotomate_sam2_preview.mov")
        filters="ProRes 4444 MOV — transparent (*.mov);;VP9 WebM — transparent (*.webm);;H.264 MP4 — black background (*.mp4)"
        out, selected_filter=QFileDialog.getSaveFileName(self,"Choose export format and destination",suggested,filters)
        if not out:return
        selected_suffix={"ProRes 4444 MOV — transparent (*.mov)":".mov",
                         "VP9 WebM — transparent (*.webm)":".webm",
                         "H.264 MP4 — black background (*.mp4)":".mp4"}.get(selected_filter,".mov")
        if not Path(out).suffix:
            out += selected_suffix
        export_format=Path(out).suffix.lower().lstrip(".")
        if export_format not in EXPORT_FORMATS:
            QMessageBox.warning(self,"Unsupported export format","Choose MOV, WebM, or MP4 in the Save dialog.")
            return
        fps=self.source_fps or (self.cap.get(cv2.CAP_PROP_FPS) if self.cap else 24.0)
        if not fps or fps<=0:fps=24.0
        self.progress.setValue(0)
        worker=Worker(self.path,out,range_start,range_end,self.index,self.positive[:],self.negative[:],
            {k:(v["positive"],v["negative"],v.get("box")) for k,v in self.corrections.items()},0,fps,
            self.source_fps_fraction or Fraction(fps).limit_denominator(100000),export_format,
            self.quality_combo.currentText(),CLEANUP_MODES[self.cleanup_combo.currentText()],self.feather_spin.value(),self.box,
            self.inset_spin.value())
        self.last_export_cleanup=worker.cleanup_mode
        self.last_export_feather=worker.feather_px
        self.last_export_inset=worker.edge_inset_px
        self.last_export_box=None if self.box is None else self.box[:]
        worker.progress.connect(self.on_progress)
        worker.done.connect(self.on_done)
        worker.cancelled.connect(self.on_cancelled)
        worker.cancelled.connect(self._quit_export_thread)
        self.status.setText("SAM 2 is processing. First run can take longer while the model loads.")
        self.start_task(worker,"export")

    def _quit_export_thread(self):
        if self.worker_thread:
            self.worker_thread.quit()

    def on_cancelled(self):
        self.progress.setValue(0)
        self.status.setText("Export cancelled. Temporary files were removed.")

    def on_progress(self,val,msg):self.progress.setValue(val);self.status.setText(msg)
    def on_done(self,path):
        self.progress.setValue(100);self.status.setText("Export complete.")
        try:
            if self.handoff:
                export_format=Path(path).suffix.lower().lstrip(".")
                manifest=publish_completed_export(self.handoff,path,self.source_fps_fraction,export_format,
                                                  self.last_export_cleanup,self.last_export_feather,self.last_export_box,
                                                  self.last_export_inset)
                detail=f"\n\nRun Workspace > Scripts > Utility > RotoMate Import Latest Export to add it to Resolve's Media Pool. The timeline will stay unchanged.\n\nExport record: {manifest}"
            else:
                detail="\n\nInspect the output before using it in a final edit."
            format_name=EXPORT_FORMATS[Path(path).suffix.lower().lstrip(".")]["name"]
            QMessageBox.information(self,"Export complete",f"Saved {format_name}:\n{path}{detail}")
        except Exception as e:
            QMessageBox.critical(self,"Export record failed",f"The movie rendered, but Resolve's import handoff could not be written:\n{e}\n\nYou can still import the movie manually:\n{path}")
    def on_failed(self,msg):
        self.status.setText("Task failed. See the error message.")
        if not self.close_pending:
            QMessageBox.critical(self,"RotoMate task failed",msg[-6000:])
    def closeEvent(self,e):
        if self.busy:
            self.close_pending=True
            self.cancel_task()
            if self.task_kind == "mask":
                self.status.setText("Closing after the current mask finishes…")
            e.ignore()
            return
        if self.cap:self.cap.release()
        e.accept()


def main():
    parser=argparse.ArgumentParser(description="RotoMate SAM 2 video rotoscoping")
    parser.add_argument("--handoff",help="JSON metadata written by the Resolve selected-clip script")
    args=parser.parse_args()
    app=QApplication(sys.argv)
    app.setApplicationName("RotoMate")
    app.setApplicationVersion("1.0.0")
    try:
        handoff=json.loads(Path(args.handoff).read_text(encoding="utf-8")) if args.handoff else None
        if handoff is not None and not isinstance(handoff, dict):
            raise ValueError("The handoff must contain a JSON object.")
    except (OSError, ValueError) as exc:
        QMessageBox.critical(None, "Cannot open Resolve handoff", str(exc))
        return 1
    w=RotoMate(handoff=handoff);w.show();return app.exec()
if __name__=="__main__":sys.exit(main())
