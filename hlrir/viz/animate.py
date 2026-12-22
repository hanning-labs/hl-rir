"""High-quality acoustic animations (`animate_wavefront` and `animate_orbit`).

Outputs universal H.264 `.mp4` (via ffmpeg) or crisp `.gif` (via Pillow)
directly from Matplotlib frames with zero external Python video dependencies.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image

from .acoustics import (
    compute_acoustic_metrics,
    evaluate_packed_wavefront,
    evaluate_packed_wavefront_3d,
    pack_wavefront_rays,
    pack_wavefront_rays_3d,
    sabine_rt60_estimate,
    synthetic_echogram_rir,
    trace_specular_paths,
    trace_wavefront_rays,
)
from .geometry import format_distance
from .palette import (
    ABSORPTION_CMAP,
    ORDER_COLORS,
    ROLE_COLORS,
    THEME,
    absorption_to_rgba,
    get_theme,
    obstacle_colors,
    shade_rgb,
    source_marker,
)
from .scene import VizScene, normalize_scene
from .static_sheet import draw_3d_room, draw_elevation, draw_floor_plan
from .wavefield import (
    WavefieldSimulation,
    field_to_rgba,
    pressure_to_rgba_lut,
    simulate_wavefield_2d,
)


# ---------------------------------------------------------------------------
# Fast canvas -> RGB -> MP4 / GIF encoder
# ---------------------------------------------------------------------------

def _canvas_to_rgb(fig: plt.Figure) -> np.ndarray:
    """Grab an even-dimension (H, W, 3) uint8 RGB frame from the already-rendered canvas."""
    buf = np.asarray(fig.canvas.buffer_rgba())
    rgb = buf[:, :, :3].copy()
    h, w, _ = rgb.shape
    # libx264 yuv420p requires even width and height
    if h % 2 == 1:
        rgb = rgb[:-1, :, :]
    if w % 2 == 1:
        rgb = rgb[:, :-1, :]
    return rgb


def _fig_to_rgb(fig: plt.Figure) -> np.ndarray:
    """Draw a Matplotlib figure and return an even-dimension (H, W, 3) uint8 RGB frame."""
    fig.canvas.draw()
    return _canvas_to_rgb(fig)


_FFMPEG_OK: bool | None = None
_AVF_HELPER_CACHE = Path(tempfile.gettempdir()) / "hlrir_avf_mp4_enc_v1"

_OBJC_AVF_ENCODER = r"""
#import <Foundation/Foundation.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreVideo/CoreVideo.h>
#import <CoreMedia/CoreMedia.h>

int main(int argc, const char * argv[]) {
    @autoreleasepool {
        if (argc != 6) { fprintf(stderr, "usage: raw_bgra mp4_out width height fps\n"); return 2; }
        NSString *rawPath = [NSString stringWithUTF8String:argv[1]];
        NSString *outPath = [NSString stringWithUTF8String:argv[2]];
        int width = atoi(argv[3]), height = atoi(argv[4]), fps = atoi(argv[5]);
        NSURL *outURL = [NSURL fileURLWithPath:outPath];
        [[NSFileManager defaultManager] removeItemAtURL:outURL error:nil];

        NSError *err = nil;
        AVAssetWriter *writer = [[AVAssetWriter alloc] initWithURL:outURL fileType:AVFileTypeMPEG4 error:&err];
        if (!writer || err) { fprintf(stderr, "writer init err: %s\n", err.localizedDescription.UTF8String); return 1; }
        NSInteger bitrate = (NSInteger)width * (NSInteger)height * 6;
        if (bitrate < 1500000) bitrate = 1500000;
        NSDictionary *settings = @{
            AVVideoCodecKey: AVVideoCodecTypeH264,
            AVVideoWidthKey: @(width),
            AVVideoHeightKey: @(height),
            AVVideoCompressionPropertiesKey: @{
                AVVideoAverageBitRateKey: @(bitrate),
                AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
            }
        };
        AVAssetWriterInput *input = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo outputSettings:settings];
        input.expectsMediaDataInRealTime = NO;
        NSDictionary *attrs = @{
            (NSString *)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
            (NSString *)kCVPixelBufferWidthKey: @(width),
            (NSString *)kCVPixelBufferHeightKey: @(height),
        };
        AVAssetWriterInputPixelBufferAdaptor *adaptor =
            [AVAssetWriterInputPixelBufferAdaptor assetWriterInputPixelBufferAdaptorWithAssetWriterInput:input sourcePixelBufferAttributes:attrs];
        [writer addInput:input];
        if (![writer startWriting]) { fprintf(stderr, "startWriting failed\n"); return 1; }
        [writer startSessionAtSourceTime:kCMTimeZero];

        FILE *fp = fopen(rawPath.UTF8String, "rb");
        if (!fp) { fprintf(stderr, "fopen failed\n"); return 1; }
        size_t frameBytes = (size_t)width * (size_t)height * 4;
        uint8_t *buf = (uint8_t *)malloc(frameBytes);
        int64_t idx = 0;
        while (fread(buf, 1, frameBytes, fp) == frameBytes) {
            while (!input.isReadyForMoreMediaData) { [NSThread sleepForTimeInterval:0.002]; }
            CVPixelBufferRef pb = NULL;
            CVPixelBufferPoolCreatePixelBuffer(NULL, adaptor.pixelBufferPool, &pb);
            if (!pb) { free(buf); fclose(fp); return 1; }
            CVPixelBufferLockBaseAddress(pb, 0);
            uint8_t *dst = (uint8_t *)CVPixelBufferGetBaseAddress(pb);
            size_t dstStride = CVPixelBufferGetBytesPerRow(pb);
            size_t srcStride = (size_t)width * 4;
            if (dstStride == srcStride) {
                memcpy(dst, buf, frameBytes);
            } else {
                for (int r = 0; r < height; r++) {
                    memcpy(dst + r * dstStride, buf + r * srcStride, srcStride);
                }
            }
            CVPixelBufferUnlockBaseAddress(pb, 0);
            [adaptor appendPixelBuffer:pb withPresentationTime:CMTimeMake(idx, fps)];
            CVPixelBufferRelease(pb);
            idx++;
        }
        free(buf); fclose(fp);
        [input markAsFinished];
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        [writer finishWritingWithCompletionHandler:^{ dispatch_semaphore_signal(sem); }];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        return (writer.status == AVAssetWriterStatusCompleted) ? 0 : 1;
    }
}
"""


def _ffmpeg_working() -> str | None:
    global _FFMPEG_OK
    ff = shutil.which("ffmpeg")
    if not ff:
        _FFMPEG_OK = False
        return None
    if _FFMPEG_OK is None:
        try:
            r = subprocess.run([ff, "-version"], capture_output=True, timeout=5)
            _FFMPEG_OK = (r.returncode == 0)
        except Exception:
            _FFMPEG_OK = False
    return ff if _FFMPEG_OK else None


def _encode_mp4_macos_avfoundation(frames: Sequence[np.ndarray], out_path: Path, fps: int) -> Path:
    """Encode H.264 MP4 via Apple's first-party AVFoundation framework."""
    clang = shutil.which("clang")
    if sys.platform != "darwin" or not clang:
        raise RuntimeError("No working ffmpeg found and macOS AVFoundation fallback unavailable.")
    if not _AVF_HELPER_CACHE.exists():
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "enc.m"
            tmp_exe = Path(td) / "enc"
            src.write_text(_OBJC_AVF_ENCODER, encoding="utf-8")
            comp = subprocess.run(
                [
                    clang, "-O2", "-fobjc-arc", str(src),
                    "-framework", "Foundation",
                    "-framework", "AVFoundation",
                    "-framework", "CoreMedia",
                    "-framework", "CoreVideo",
                    "-o", str(tmp_exe),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if comp.returncode != 0:
                raise RuntimeError(f"AVFoundation helper build failed: {comp.stderr}")
            shutil.copy2(tmp_exe, _AVF_HELPER_CACHE)

    h, w, _ = frames[0].shape
    with tempfile.NamedTemporaryFile(suffix=".bgra", delete=False) as tf:
        raw_path = Path(tf.name)
        alpha = np.full((h, w, 1), 255, dtype=np.uint8)
        for rgb in frames:
            bgra = np.concatenate([rgb[:, :, ::-1], alpha], axis=2)
            tf.write(np.ascontiguousarray(bgra).tobytes())
    try:
        res = subprocess.run(
            [str(_AVF_HELPER_CACHE), str(raw_path), str(out_path), str(w), str(h), str(fps)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if res.returncode != 0:
            raise RuntimeError(f"AVFoundation MP4 encoding failed: {res.stderr}")
    finally:
        raw_path.unlink(missing_ok=True)
    return out_path


def _save_video_or_gif(
    frames: Sequence[np.ndarray],
    out_path: Path,
    fps: int = 24,
) -> Path:
    if not frames:
        raise ValueError("Cannot save animation with zero frames.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix.lower()

    if ext == ".gif":
        pil_frames = [
            Image.fromarray(f).quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
            for f in frames
        ]
        duration_ms = max(int(round(1000.0 / max(fps, 1))), 20)
        pil_frames[0].save(
            out_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=True,
        )
        return out_path

    if ext in (".webp", ".apng"):
        pil_frames = [Image.fromarray(f) for f in frames]
        duration_ms = max(int(round(1000.0 / max(fps, 1))), 20)
        save_kw: dict[str, Any] = dict(save_all=True, append_images=pil_frames[1:], duration=duration_ms, loop=0)
        if ext == ".webp":
            save_kw["quality"] = 86
        pil_frames[0].save(out_path, **save_kw)
        return out_path

    if ext in (".mp4", ".mov", ".webm", ".mkv"):
        ffmpeg = _ffmpeg_working()
        if ffmpeg:
            h, w, _ = frames[0].shape
            cmd = [
                ffmpeg,
                "-y",
                "-loglevel", "error",
                "-f", "rawvideo",
                "-vcodec", "rawvideo",
                "-pix_fmt", "rgb24",
                "-s", f"{w}x{h}",
                "-r", str(fps),
                "-i", "-",
            ]
            if ext == ".webm":
                cmd += ["-c:v", "libvpx-vp9", "-crf", "28", "-b:v", "0", str(out_path)]
            else:
                cmd += [
                    "-c:v", "libx264",
                    "-pix_fmt", "yuv420p",
                    "-crf", "18",
                    "-preset", "fast",
                    "-movflags", "+faststart",
                    str(out_path),
                ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            assert proc.stdin is not None
            for f in frames:
                proc.stdin.write(np.ascontiguousarray(f).tobytes())
            proc.stdin.close()
            stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg encoding failed (rc={rc}): {stderr}")
            return out_path
        if ext in (".mp4", ".mov") and sys.platform == "darwin":
            return _encode_mp4_macos_avfoundation(frames, out_path, fps=fps)
        raise RuntimeError(
            f"A working ffmpeg binary is required to encode {ext} animations (or pass a .gif/.webp output path)."
        )

    raise ValueError(f"Unsupported animation format {ext!r}. Use .mp4, .gif, or .webp.")


# ---------------------------------------------------------------------------
# Public API: animate_wavefront
# ---------------------------------------------------------------------------

def _project_pts_3d(
    pts_3d: np.ndarray, proj_m: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Project `(N, 3)` 3D world points into `(N, 2)` overlay coords and `(N,)` depth."""
    if len(pts_3d) == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    x2, y2, z2 = proj3d.proj_transform(pts_3d[:, 0], pts_3d[:, 1], pts_3d[:, 2], proj_m)
    return np.column_stack([x2, y2]), np.asarray(z2, dtype=np.float64)


class _WavePlaneProjector3D:
    """Exact projective homography sampler mapping a 2D FDTD grid onto `z = z_s` in `Axes3D`."""

    def __init__(
        self,
        wf: WavefieldSimulation,
        proj_m: np.ndarray,
        view_bounds: tuple[float, float, float, float],
        width_px: int,
        height_px: int,
    ) -> None:
        self.width_px = max(int(width_px), 8)
        self.height_px = max(int(height_px), 8)
        vx0, vy0, vw, vh = view_bounds
        ny, nx = wf.frames.shape[1], wf.frames.shape[2]
        z_s = float(wf.slice_z)

        # 3x3 world (x, y, 1) on plane z = z_s -> projected 2D (x_proj, y_proj, w)
        h_w2p = np.column_stack(
            [
                proj_m[[0, 1, 3], 0],
                proj_m[[0, 1, 3], 1],
                proj_m[[0, 1, 3], 2] * z_s + proj_m[[0, 1, 3], 3],
            ]
        )
        h_p2w = np.linalg.inv(h_w2p)

        cols = np.arange(self.width_px, dtype=np.float64)
        rows = np.arange(self.height_px, dtype=np.float64)
        xp = vx0 + (cols + 0.5) / float(self.width_px) * vw
        yp = (vy0 + vh) - (rows + 0.5) / float(self.height_px) * vh
        xxp, yyp = np.meshgrid(xp, yp)

        wh = h_p2w[2, 0] * xxp + h_p2w[2, 1] * yyp + h_p2w[2, 2]
        safe_wh = np.where(np.abs(wh) > 1e-12, wh, 1.0)
        wx = (h_p2w[0, 0] * xxp + h_p2w[0, 1] * yyp + h_p2w[0, 2]) / safe_wh
        wy = (h_p2w[1, 0] * xxp + h_p2w[1, 1] * yyp + h_p2w[1, 2]) / safe_wh

        gx = (wx - wf.x0) / wf.dx - 0.5
        gy = (wy - wf.y0) / wf.dx - 0.5
        in_grid = (gx >= 0.0) & (gx < nx - 1.0001) & (gy >= 0.0) & (gy < ny - 1.0001)
        iy_n = np.clip(np.round(gy).astype(np.int32), 0, ny - 1)
        ix_n = np.clip(np.round(gx).astype(np.int32), 0, nx - 1)
        valid = in_grid & wf.air_mask[iy_n, ix_n]

        v_rows, v_cols = np.nonzero(valid)
        self.v_rows = v_rows
        self.v_cols = v_cols
        gx_v = gx[valid]
        gy_v = gy[valid]
        self.ix0 = np.floor(gx_v).astype(np.int32)
        self.iy0 = np.floor(gy_v).astype(np.int32)
        self.ix1 = np.minimum(self.ix0 + 1, nx - 1)
        self.iy1 = np.minimum(self.iy0 + 1, ny - 1)
        fx = (gx_v - self.ix0).astype(np.float32)
        fy = (gy_v - self.iy0).astype(np.float32)
        self.w00 = (1.0 - fx) * (1.0 - fy)
        self.w01 = fx * (1.0 - fy)
        self.w10 = (1.0 - fx) * fy
        self.w11 = fx * fy
        self._buf = np.zeros((self.height_px, self.width_px, 4), dtype=np.uint8)

    def render_frame(self, p_grid: np.ndarray, lut: np.ndarray, scale: float) -> np.ndarray:
        """Bilinearly project signed pressure field `p_grid` into `(H, W, 4)` uint8 RGBA."""
        self._buf.fill(0)
        if self.v_rows.size == 0:
            return self._buf
        p_val = (
            self.w00 * p_grid[self.iy0, self.ix0]
            + self.w01 * p_grid[self.iy0, self.ix1]
            + self.w10 * p_grid[self.iy1, self.ix0]
            + self.w11 * p_grid[self.iy1, self.ix1]
        )
        norm = np.arcsinh(np.float32(scale) * p_val) / np.float32(math.asinh(max(scale, 1.0)))
        norm = np.clip(norm, -1.0, 1.0)
        idx = np.clip(np.round((norm * 0.5 + 0.5) * (lut.shape[0] - 1)).astype(np.int32), 0, lut.shape[0] - 1)
        self._buf[self.v_rows, self.v_cols] = lut[idx]
        return self._buf


def _render_3d_above_plane_rgba(
    scene: VizScene,
    z_slice: float,
    ax_room: Any,
    *,
    figsize: tuple[float, float],
    dpi: int,
    elev: float,
    azim: float,
    zoom: float = 0.92,
) -> np.ndarray:
    """Render all 3D furniture/objects, sources & mics strictly ABOVE `z_slice` onto transparent RGBA.

    For any elevated camera (`elev > 0`), geometry with `z > z_slice` is guaranteed
    closer to the camera than the horizontal wave plane `z = z_slice`, giving exact
    3D depth occlusion where tables, chairs, sofas, plants, people, and robots rise
    cleanly up out of the glowing acoustic pressure wave!
    """
    fig_fg = plt.figure(figsize=figsize, dpi=dpi, facecolor=(0.0, 0.0, 0.0, 0.0))
    fig_fg.patch.set_alpha(0.0)
    ax_fg = fig_fg.add_axes(ax_room.get_position(), projection="3d")
    ax_fg.set_facecolor((0.0, 0.0, 0.0, 0.0))
    ax_fg.patch.set_alpha(0.0)

    el_r = math.radians(elev)
    az_r = math.radians(azim)
    eye = np.array(
        [math.cos(el_r) * math.cos(az_r), math.cos(el_r) * math.sin(az_r), math.sin(el_r)],
        dtype=float,
    )

    obs_polys: list[np.ndarray] = []
    obs_fc: list[tuple[float, float, float, float]] = []
    obs_ec: list[str] = []
    obs_lw: list[float] = []
    front_outlines: list[np.ndarray] = []

    for w in scene.walls:
        if len(w.triangles) == 0:
            continue
        vz = w.vertices[:, 2]
        if float(vz.max()) <= z_slice + 1e-3:
            continue

        if w.is_shell:
            if w.role != "open_boundary" and float(np.dot(w.normal, eye)) > 0.10:
                v_clip = w.vertices.copy()
                v_clip[:, 2] = np.maximum(v_clip[:, 2], z_slice)
                front_outlines.append(v_clip)
            continue

        if w.role == "open_boundary":
            continue

        # Skip downward/horizontal faces resting below z_slice
        if abs(float(w.normal[2])) > 0.9 and float(np.mean(vz)) <= z_slice + 1e-3:
            continue

        v_use = w.vertices.copy()
        if float(vz.min()) < z_slice:
            v_use[:, 2] = np.maximum(v_use[:, 2], z_slice)
        base = absorption_to_rgba(w.mean_absorption, role=w.role, material_tag=w.material_tag, alpha=0.92)
        shaded = shade_rgb(base, w.normal, ambient=0.58)
        _, edge_hex = obstacle_colors(w.role, w.material_tag)
        for tri in w.triangles:
            tri_pts = v_use[tri]
            # Skip collapsed zero-area triangles after z clipping
            if float(np.linalg.norm(np.cross(tri_pts[1] - tri_pts[0], tri_pts[2] - tri_pts[0]))) < 1e-7:
                continue
            obs_polys.append(tri_pts)
            obs_fc.append(shaded)
            obs_ec.append(edge_hex)
            obs_lw.append(0.35)

    if obs_polys:
        c_obs = Poly3DCollection(obs_polys, facecolors=obs_fc, edgecolors=obs_ec, linewidths=obs_lw, zsort="average")
        c_obs.set_zorder(5)
        ax_fg.add_collection3d(c_obs)

    for poly in front_outlines:
        if len(poly) >= 3:
            pts = np.vstack([poly, poly[0]])
            ax_fg.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=THEME.get("front_outline_3d", "#64748B"), lw=0.68, alpha=0.26, zorder=8)

    # Sources & microphones above the wave plane
    for s in scene.sources:
        p = s.position
        if p[2] >= z_slice - 0.04:
            if p[2] > z_slice + 0.05:
                ax_fg.plot([p[0], p[0]], [p[1], p[1]], [z_slice, p[2]], color=s.color, lw=0.85, ls=":", alpha=0.55)
            ms = 120 if s.role == "event" else (55 if s.role == "noise" else 40)
            ax_fg.scatter(
                [p[0]], [p[1]], [p[2]],
                s=ms, c=[s.color], marker=source_marker(s.role),
                edgecolors=THEME.get("marker_edge", "white"), linewidths=0.7, depthshade=False, zorder=25,
            )

    if scene.mics.count > 0:
        mp = scene.mics.positions
        above_m = mp[:, 2] >= z_slice - 0.04
        if np.any(above_m):
            mp_a = mp[above_m]
            ax_fg.scatter(
                mp_a[:, 0], mp_a[:, 1], mp_a[:, 2],
                s=36, c=ROLE_COLORS["mic"], marker="o",
                edgecolors=THEME.get("marker_edge", "white"), linewidths=0.7, depthshade=False, zorder=26,
            )

    # Match ax_room projection 1-to-1 while hiding all axes panes/ticks/labels
    ax_fg.set_xlim(*ax_room.get_xlim())
    ax_fg.set_ylim(*ax_room.get_ylim())
    ax_fg.set_zlim(*ax_room.get_zlim())
    lo, hi = scene.bbox[0], scene.bbox[1]
    dims = np.maximum(hi - lo, 0.5)
    box_asp = np.maximum(dims / float(np.max(dims)), 0.18)
    try:
        ax_fg.set_box_aspect(box_asp, zoom=zoom)
    except TypeError:
        ax_fg.set_box_aspect(box_asp)
    ax_fg.view_init(elev=elev, azim=azim)
    for axis in (ax_fg.xaxis, ax_fg.yaxis, ax_fg.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor((0.0, 0.0, 0.0, 0.0))
        axis.line.set_color((0.0, 0.0, 0.0, 0.0))
        axis._axinfo["grid"]["color"] = (0.0, 0.0, 0.0, 0.0)
        axis.set_ticks([])
    ax_fg.set_xlabel("")
    ax_fg.set_ylabel("")
    ax_fg.set_zlabel("")

    fig_fg.canvas.draw()
    buf = np.asarray(fig_fg.canvas.buffer_rgba())
    h_fig, w_fig, _ = buf.shape
    bb = ax_room.bbox
    x_lt = max(0, int(round(bb.x0)))
    x_rt = min(w_fig, int(round(bb.x1)))
    y_top = max(0, h_fig - int(round(bb.y1)))
    y_bot = min(h_fig, h_fig - int(round(bb.y0)))
    fg_crop = buf[y_top:y_bot, x_lt:x_rt].copy()
    plt.close(fig_fg)
    return fg_crop


def animate_wavefront(
    env: Any,
    out: str | Path,
    *,
    source_idx: int = 0,
    duration_s: float | None = None,
    n_frames: int = 180,
    fps: int = 30,
    n_rays: int | None = None,
    max_bounces: int | None = None,
    style: str = "particles",
    grid_res: int = 220,
    reflected_arcs: bool = True,
    particle_size: float | None = None,
    blit: bool = True,
    view: str = "auto",
    slice_z: float | None = None,
    elev: float = 26.0,
    azim: float = -54.0,
    orbit_deg: float = 0.0,
    dpi: int = 100,
    figsize: tuple[float, float] = (12.8, 7.2),
    title: str | None = None,
    npz_path: str | Path | None = None,
    preview_out: str | Path | None = None,
    preview_fraction: float = 0.42,
) -> Path:
    """Render an acoustic wavefront propagation animation synced with RIR & EDC.

    Shows:
      - Left: Architectural floor plan (XY), Side Elevation (XZ/YZ on tall
        vertical shafts when `view="auto"`), or full 3D Architectural Cutaway
        (`view="3d"`) with a 3D isotropic Fibonacci-sphere wave cloud bouncing
        in X, Y, and Z off floors, ceilings, walls, and multi-part 3D objects,
        with wall/object impact ripples, progressive specular source->wall->mic
        paths, and mic arrival rings.
      - Right: Synchronized RIR waveform (with live time-cursor), Schroeder
        Energy Decay Curve (with moving energy marker), and per-mic live
        impulse arrival / energy bars.

    Automatically works even when `room.rir` has not been computed (uses a
    geometric specular impulse echogram on the right panels).
    """
    scene = normalize_scene(env, npz_path=npz_path, title=title)
    out_path = Path(out)
    src = scene.primary_source(source_idx)
    if src is None:
        raise ValueError("animate_wavefront requires at least one sound source in the scene.")

    c = scene.sound_speed
    paths = trace_specular_paths(scene, source_idx=source_idx, max_order=2)
    dims = scene.dims
    diag = float(np.linalg.norm(dims))

    # Choose visual style ("particles" or continuous FDTD "wavefield") and projection mode
    style_l = (style or "particles").lower()
    if style_l not in ("particles", "wavefield"):
        raise ValueError(f"Unsupported style={style!r}; expected 'particles' or 'wavefield'.")
    is_wavefield = style_l == "wavefield"

    view_l = (view or "auto").lower()
    is_3d = view_l == "3d"
    if view_l == "auto":
        if dims[2] / max(dims[0], dims[1], 1e-6) > 1.25:
            plane = "xz" if dims[0] >= dims[1] else "yz"
        else:
            plane = "xy"
    elif view_l in ("xy", "xz", "yz", "3d"):
        plane = view_l
    else:
        raise ValueError(f"Unsupported view={view!r}; expected 'auto', 'xy', 'xz', 'yz', or '3d'.")

    if n_rays is None:
        n_rays_eff = 540 if is_3d else 240
    else:
        n_rays_eff = int(n_rays)
    max_bounces_eff = (5 if is_3d else 3) if max_bounces is None else int(max_bounces)

    if plane == "xy":
        ax0, ax1 = 0, 1
    elif plane == "xz":
        ax0, ax1 = 0, 2
    else:
        ax0, ax1 = 1, 2

    # Determine acoustic simulation time window to animate
    if duration_s is None:
        direct_arrs = [p.arrival_time_s for p in paths if p.order == 0]
        refl_arrs = [p.arrival_time_s for p in paths if p.order > 0]
        t_ref = max(refl_arrs) if refl_arrs else (max(direct_arrs) * 2.5 if direct_arrs else diag / c * 1.5)
        t_max = max(t_ref * 1.25, (diag / c) * 1.55, 0.036)
        t_max = min(t_max, 0.35)
    else:
        t_max = max(float(duration_s), 0.005)

    times_s = np.linspace(0.0, t_max, n_frames)
    max_dist = c * t_max * 1.05
    wf_sim: WavefieldSimulation | None = None
    rays = []
    if is_wavefield:
        wf_sim = simulate_wavefield_2d(
            scene,
            source_idx=source_idx,
            times_s=times_s,
            plane="xy" if is_3d else plane,
            slice_z=slice_z,
            grid_res=grid_res,
        )
    else:
        rays = trace_wavefront_rays(
            scene,
            source_idx=source_idx,
            n_rays=n_rays_eff,
            max_bounces=max_bounces_eff,
            mode_3d=is_3d,
            plane="xy" if is_3d else plane,
            max_dist_m=max_dist,
            slice_z=slice_z,
        )

    # Prepare RIR signal (real or geometric echogram fallback)
    rir = scene.rir_for_source(source_idx)
    if rir is not None and rir.size > 0 and scene.rirs is not None:
        fs = scene.rirs.fs
        rir_data = np.asarray(rir, dtype=np.float64)
        if rir_data.ndim == 1:
            rir_data = rir_data[None, :]
        is_real_rir = True
    else:
        fs = 16000
        rir_data = synthetic_echogram_rir(paths, max(scene.mics.count, 1), fs=fs, duration_s=max(t_max * 1.25, 0.08)).astype(np.float64)
        is_real_rir = False

    metrics = compute_acoustic_metrics(
        rir_data, fs,
        mic_positions=scene.mics.positions if scene.mics.count == rir_data.shape[0] else None,
        sound_speed=c,
    )

    n_mics_rir = rir_data.shape[0]
    pk = float(np.max(np.abs(rir_data))) or 1.0
    rir_norm = rir_data / pk
    n_win = min(rir_norm.shape[1], max(int(round(t_max * fs)), 32))
    step = max(1, n_win // 1200)
    t_rir_ms = np.arange(0, n_win, step) / float(fs) * 1000.0
    rir_ds = rir_norm[:, :n_win:step]

    # Align geometric time t=0 to RIR time axis (handle post-processed onset-trimmed bank RIRs!)
    direct_t0 = min((p.arrival_time_s for p in paths if p.order == 0), default=0.0)
    rir_t0 = float(metrics.onset_times_s.min())
    # If the RIR was onset-trimmed to ~0 ms (like robot_v1 bank npzs), align RIR cursor smoothly
    rir_time_offset_s = 0.0
    if is_real_rir and direct_t0 > 0.004 and rir_t0 < 0.35 * direct_t0:
        rir_time_offset_s = rir_t0 - direct_t0

    # Precompute cumulative RMS envelope per mic for live arrival meter
    env_win = max(1, int(round(0.0025 * fs)))
    kernel = np.ones(env_win) / env_win
    mic_env = np.zeros((n_mics_rir, len(t_rir_ms)), dtype=np.float64)
    for m in range(n_mics_rir):
        sq = np.convolve(rir_norm[m, :n_win] ** 2, kernel, mode="same")
        mic_env[m] = np.sqrt(np.maximum(sq[::step], 0.0))
    env_max = float(np.max(mic_env)) or 1.0
    mic_env /= env_max

    # --- Build static figure skeleton ---
    fig = plt.figure(figsize=figsize, dpi=dpi, facecolor=THEME["fig_bg"])

    short_title = scene.title if len(scene.title) <= 52 else scene.title[:49] + "..."
    sub_full = f"Acoustic Wavefront Propagation · {scene.subtitle}"
    short_sub = sub_full if len(sub_full) <= 116 else sub_full[:113] + "..."
    fig.text(
        0.02, 0.974, short_title,
        fontsize=13.0, fontweight="bold", color=THEME["ink"], va="top", ha="left",
    )
    fig.text(
        0.02, 0.936, short_sub,
        fontsize=8.3, color=THEME["ink_muted"], va="top", ha="left",
    )
    hud_text = fig.text(
        0.98, 0.968, "",
        fontsize=8.6, fontweight="bold", family="monospace", color=THEME["accent_dark"],
        va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.30", fc=THEME["badge_bg"], ec=THEME["badge_border"], lw=0.8),
    )

    if is_3d:
        # Clean gutter separating 3D Z-axis labels from the right-side acoustic stack
        ax_room = fig.add_axes([0.018, 0.068, 0.510, 0.818], projection="3d")
        gs_right = GridSpec(
            3, 1, figure=fig,
            left=0.605, right=0.975, top=0.888, bottom=0.075,
            hspace=0.42,
            height_ratios=[1.1, 1.0, 0.92],
        )
        ax_wv = fig.add_subplot(gs_right[0, 0])
        ax_edc = fig.add_subplot(gs_right[1, 0])
        ax_bar = fig.add_subplot(gs_right[2, 0])
    else:
        gs = GridSpec(
            3, 12, figure=fig,
            left=0.048, right=0.975, top=0.888, bottom=0.075,
            hspace=0.42, wspace=0.52,
            height_ratios=[1.1, 1.0, 0.92],
        )
        ax_room = fig.add_subplot(gs[:, 0:7])
        ax_wv = fig.add_subplot(gs[0, 7:12])
        ax_edc = fig.add_subplot(gs[1, 7:12])
        ax_bar = fig.add_subplot(gs[2, 7:12])

    # Static room base (3D cutaway, floor plan XY, or elevation for vertical shafts)
    if is_3d:
        draw_3d_room(
            ax_room,
            scene,
            paths=None,
            elev=elev,
            azim=azim,
            cutaway=True,
            show_stems=True,
            show_title=False,
            zoom=0.92,
        )
        if is_wavefield and wf_sim is not None:
            plane_label = f"3D Pressure (z = {wf_sim.slice_z:.2f} m)"
        else:
            plane_label = "3D Cutaway"
    elif plane == "xy":
        draw_floor_plan(ax_room, scene, paths=None, show_paths=False, show_labels=True, show_title=False)
        z_slice_val = (
            float(wf_sim.slice_z)
            if (is_wavefield and wf_sim is not None)
            else (float(rays[0].points[0, 2]) if rays else float(src.position[2]))
        )
        plane_label = f"Plan XY (z = {z_slice_val:.2f} m)"
    else:
        draw_elevation(
            ax_room, scene, paths=None,
            axis_idx=ax0, show_labels=True, show_title=False, equal_aspect=True,
        )
        plane_label = f"Elevation {plane.upper()}"
    if is_wavefield:
        ax_room.set_title(
            f"Acoustic Wavefield · {plane_label} · c = {c:.0f} m/s",
            fontsize=10.0, fontweight="bold", color=THEME["ink"], pad=5, loc="left",
        )
    else:
        ax_room.set_title(
            f"Wavefront & Early Reflections · {plane_label} ({src.name} · c = {c:.0f} m/s)",
            fontsize=10.0, fontweight="bold", color=THEME["ink"], pad=5, loc="left",
        )

    # For 3D view, lock a transparent 2D overlay axes to ax_room's exact projected viewport
    # so 500+ depth-sorted 3D particles or the projective FDTD wave plane blit at 0.0 px error!
    ax_dyn = ax_room
    proj_m: np.ndarray | None = None
    z_near = -1.1
    z_far = -0.9
    wf_projector_3d: _WavePlaneProjector3D | None = None
    im_wave: Any = None
    im_fg_3d: Any = None
    wf_lut: np.ndarray | None = pressure_to_rgba_lut(get_theme()) if is_wavefield else None
    if is_3d:
        fig.canvas.draw()
        proj_m = ax_room.get_proj()
        ax_ov = fig.add_axes(ax_room.get_position(), frameon=False)
        ax_ov.patch.set_alpha(0.0)
        vx0, vy0, vw, vh = ax_room.viewLim.bounds
        ax_ov.set_xlim(vx0, vx0 + vw)
        ax_ov.set_ylim(vy0, vy0 + vh)
        ax_ov.set_xticks([])
        ax_ov.set_yticks([])
        ax_ov.set_zorder(ax_room.get_zorder() + 2)
        ax_dyn = ax_ov

        lo_b, hi_b = scene.bbox[0], scene.bbox[1]
        corners_3d = np.array(
            [[x, y, z] for x in (lo_b[0], hi_b[0]) for y in (lo_b[1], hi_b[1]) for z in (lo_b[2], hi_b[2])],
            dtype=np.float64,
        )
        _, cz = _project_pts_3d(corners_3d, proj_m)
        z_near = float(np.min(cz))
        z_far = float(np.max(cz))

        if is_wavefield and wf_sim is not None:
            fg_rgba = _render_3d_above_plane_rgba(
                scene,
                wf_sim.slice_z,
                ax_room,
                figsize=figsize,
                dpi=dpi,
                elev=elev,
                azim=azim,
                zoom=0.92,
            )
            h_ov, w_ov = fg_rgba.shape[0], fg_rgba.shape[1]
            wf_projector_3d = _WavePlaneProjector3D(
                wf_sim, proj_m, (vx0, vy0, vw, vh), w_ov, h_ov
            )
            im_wave = ax_dyn.imshow(
                np.zeros((h_ov, w_ov, 4), dtype=np.uint8),
                origin="upper",
                extent=[vx0, vx0 + vw, vy0, vy0 + vh],
                aspect="auto",
                interpolation="nearest",
                zorder=8,
            )
            im_fg_3d = ax_dyn.imshow(
                fg_rgba,
                origin="upper",
                extent=[vx0, vx0 + vw, vy0, vy0 + vh],
                aspect="auto",
                interpolation="nearest",
                zorder=9,
            )
    elif is_wavefield and wf_sim is not None:
        ny_w, nx_w = wf_sim.frames.shape[1], wf_sim.frames.shape[2]
        im_wave = ax_room.imshow(
            np.zeros((ny_w, nx_w, 4), dtype=np.uint8),
            origin="lower",
            extent=[wf_sim.x0, wf_sim.x1, wf_sim.y0, wf_sim.y1],
            interpolation="bilinear",
            zorder=8,
        )

    # Legend in room panel
    if is_wavefield:
        leg_h = [
            Line2D([0], [0], color=ORDER_COLORS[0], lw=3.0, label="Compression (+p)"),
            Line2D([0], [0], color=ORDER_COLORS[2], lw=3.0, label="Rarefaction (-p)"),
            Line2D([0], [0], color=ORDER_COLORS[1], lw=1.4, label="1st-order specular"),
        ]
    else:
        leg_h = [
            Line2D([0], [0], color=ORDER_COLORS[0], lw=2.2, label="Direct wavefront"),
            Line2D([0], [0], color=ORDER_COLORS[1], lw=1.8, label="1st reflection"),
            Line2D([0], [0], color=ORDER_COLORS[2], lw=1.4, label="2nd reflection"),
            Line2D([0], [0], color=ORDER_COLORS[3], lw=1.2, label="3rd reflection"),
        ]
    room_legend = ax_dyn.legend(
        handles=leg_h, loc="upper right", fontsize=7.2,
        frameon=True, facecolor=THEME["badge_bg"], edgecolor=THEME["panel_border"],
        framealpha=0.92, labelcolor=THEME["ink"],
    )

    # Dynamic artists in room panel (fine-resolution trails + coherent arcs + micro-particles)
    if is_3d:
        tail_lw = float(np.clip(0.90 * math.sqrt(360.0 / max(n_rays_eff, 96)), 0.48, 1.15))
        base_pt_size = (
            float(particle_size)
            if particle_size is not None
            else float(np.clip(8.0 * (360.0 / max(n_rays_eff, 96)) ** 0.55, 3.6, 13.0))
        )
    else:
        tail_lw = float(np.clip(1.05 * math.sqrt(96.0 / max(n_rays_eff, 36)), 0.55, 1.25))
        base_pt_size = (
            float(particle_size)
            if particle_size is not None
            else float(np.clip(10.5 * (96.0 / max(n_rays_eff, 36)) ** 0.72, 3.2, 14.0))
        )
    lc_tails = LineCollection([], linewidths=tail_lw, capstyle="round", zorder=10)
    lc_refl_arcs = LineCollection([], linewidths=1.2, capstyle="round", zorder=11)
    lc_direct_arc = LineCollection([], colors=ORDER_COLORS[0], linewidths=2.0, alpha=0.90, capstyle="round", zorder=12)
    lc_spec = LineCollection([], linewidths=1.45, capstyle="round", zorder=13)
    ax_dyn.add_collection(lc_tails)
    ax_dyn.add_collection(lc_refl_arcs)
    ax_dyn.add_collection(lc_direct_arc)
    ax_dyn.add_collection(lc_spec)

    sc_tips = ax_dyn.scatter([], [], s=base_pt_size, edgecolors="none", zorder=14)
    sc_hits = ax_dyn.scatter([], [], s=40, facecolors="none", edgecolors=THEME.get("hit_ring", "#F59E0B"), linewidths=1.35, zorder=15)
    sc_mic_pulse = ax_dyn.scatter([], [], s=130, facecolors="none", edgecolors=ROLE_COLORS["mic"], linewidths=2.1, zorder=16)

    # --- Static RIR waveform panel ---
    ax_wv.set_facecolor(THEME["panel_bg"])
    t_disp_ms = t_rir_ms - rir_time_offset_s * 1000.0
    for m in range(1, n_mics_rir):
        ax_wv.plot(t_disp_ms, rir_ds[m], color=THEME.get("wave_bg", "#CBD5E1"), lw=0.5, alpha=0.45, zorder=1)
    ax_wv.plot(t_disp_ms, rir_ds[0], color=THEME.get("wave_bg", "#CBD5E1"), lw=0.85, zorder=2)
    (line_wv_active,) = ax_wv.plot([], [], color=ROLE_COLORS["mic"], lw=1.1, zorder=4)
    cursor_wv = ax_wv.axvline(0.0, color=ORDER_COLORS[0], lw=1.6, zorder=6)
    ax_wv.axhline(0.0, color=THEME["grid"], lw=0.6)
    ax_wv.set_xlim(0.0, t_max * 1000.0)
    ax_wv.set_ylim(-1.12, 1.15)
    ax_wv.grid(True, color=THEME["grid"], lw=0.5)
    ax_wv.tick_params(labelsize=7.5, colors=THEME["ink_subtle"])
    ax_wv.set_ylabel("Norm. amp", fontsize=8, color=THEME["ink_muted"])
    for sp in ax_wv.spines.values():
        sp.set_edgecolor(THEME["panel_border"])
        sp.set_linewidth(0.8)
    wv_tag = "Measured RIR" if is_real_rir else "Geometric Echogram (no RIR)"
    ax_wv.set_title(f"{wv_tag} (M1 highlighted)", fontsize=9.5, fontweight="bold", color=THEME["ink"], pad=3, loc="left")

    # --- Static Schroeder EDC panel ---
    ax_edc.set_facecolor(THEME["panel_bg"])
    edc_t_disp_ms = (metrics.edc_time_s - rir_time_offset_s) * 1000.0
    ax_edc.plot(edc_t_disp_ms, metrics.edc_db[0], color=ROLE_COLORS["mic"], lw=1.4, zorder=3)
    if metrics.rt60_fit_line is not None and metrics.rt60_s is not None:
        tl, yl = metrics.rt60_fit_line
        ax_edc.plot((tl - rir_time_offset_s) * 1000.0, yl, color=THEME.get("fit_line", "#94A3B8"), lw=1.1, ls="--", zorder=2)
    cursor_edc = ax_edc.axvline(0.0, color=ORDER_COLORS[0], lw=1.4, zorder=5)
    (dot_edc,) = ax_edc.plot([], [], marker="o", ms=7, color=ORDER_COLORS[0], mec=THEME.get("marker_edge", "white"), mew=0.9, zorder=7)
    ax_edc.set_xlim(0.0, t_max * 1000.0)
    in_win = (edc_t_disp_ms >= 0.0) & (edc_t_disp_ms <= t_max * 1000.0)
    min_edc_win = float(np.min(metrics.edc_db[0, in_win])) if np.any(in_win) else -30.0
    edc_ymin = max(-62.0, min(min_edc_win - 8.0, -20.0))
    ax_edc.set_ylim(edc_ymin, 3.0)
    ax_edc.grid(True, color=THEME["grid"], lw=0.5)
    ax_edc.tick_params(labelsize=7.5, colors=THEME["ink_subtle"])
    ax_edc.set_xlabel("Propagation Time (ms)", fontsize=8, color=THEME["ink_muted"])
    ax_edc.set_ylabel("EDC (dB)", fontsize=8, color=THEME["ink_muted"])
    for sp in ax_edc.spines.values():
        sp.set_edgecolor(THEME["panel_border"])
        sp.set_linewidth(0.8)
    rt_str = f"RT60 {metrics.rt60_s:.2f} s" if metrics.rt60_s is not None else "Early Decay"
    ax_edc.set_title(f"Schroeder Energy Decay ({rt_str})", fontsize=9.5, fontweight="bold", color=THEME["ink"], pad=3, loc="left")

    # --- Live Per-Mic Impulse / Arrival Meter ---
    ax_bar.set_facecolor(THEME["panel_bg"])
    n_show_mics = min(n_mics_rir, 8)
    y_pos = np.arange(n_show_mics)
    bars = ax_bar.barh(y_pos, np.zeros(n_show_mics), height=0.62, color=ROLE_COLORS["mic"], alpha=0.85, zorder=4)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([f"M{i + 1}" for i in range(n_show_mics)], fontsize=7.8, color=THEME["ink"])
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0.0, 1.08)
    ax_bar.set_xlabel("Live Channel Energy (norm.)", fontsize=8, color=THEME["ink_muted"])
    ax_bar.grid(True, axis="x", color=THEME["grid"], lw=0.5)
    ax_bar.tick_params(labelsize=7.5, colors=THEME["ink_subtle"])
    for sp in ax_bar.spines.values():
        sp.set_edgecolor(THEME["panel_border"])
        sp.set_linewidth(0.8)
    ax_bar.set_title("Per-Mic Live Arrival & Energy", fontsize=9.5, fontweight="bold", color=THEME["ink"], pad=3, loc="left")

    # Pre-split specular paths & pre-pack wavefront rays for vectorized per-frame eval
    direct_paths = [p for p in paths if p.order == 0]
    m0_spec = [p for p in paths if p.mic_idx == 0 and p.order <= 1][:10]
    m0_spec_packed = [
        (
            p.order,
            p.points[:, :3] if is_3d else p.points[:, [ax0, ax1]],
            np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p.points, axis=0), axis=1))]),
            matplotlib.colors.to_rgb(ORDER_COLORS.get(p.order, ORDER_COLORS[1])),
        )
        for p in m0_spec
    ]
    packed_rays_3d = pack_wavefront_rays_3d(rays, walls=scene.walls) if (is_3d and not is_wavefield) else None
    packed_rays = None if (is_3d or is_wavefield) else pack_wavefront_rays(rays, ax0, ax1)
    order_rgb = np.array(
        [matplotlib.colors.to_rgb(ORDER_COLORS[k]) for k in (0, 1, 2, 3)],
        dtype=np.float64,
    )
    hit_rgb = np.array(
        matplotlib.colors.to_rgb(THEME.get("hit_ring", "#F59E0B")),
        dtype=np.float64,
    )
    obs_hit_rgb = np.array(
        matplotlib.colors.to_rgb(ORDER_COLORS[0]),
        dtype=np.float64,
    )
    mic_rgb = np.array(matplotlib.colors.to_rgb(ROLE_COLORS["mic"]), dtype=np.float64)

    # Set up Agg blitting so the static floor plan / 3D cutaway, furniture, and axes draw only once.
    # Disable static bg blitting if 3D camera is orbiting frame-by-frame.
    use_blit = bool(blit) and (not is_3d or abs(float(orbit_deg)) <= 1e-3)
    room_overlay_texts = [] if is_3d else [t for t in ax_room.texts if t.get_zorder() >= 15]
    # Also lift source & mic markers above the 2D wavefield image so they stay razor-sharp!
    room_overlay_markers = (
        [l for l in ax_room.lines if l.get_zorder() >= 10]
        + [c for c in ax_room.collections if c not in (lc_tails, lc_refl_arcs, lc_direct_arc, lc_spec, sc_tips, sc_hits, sc_mic_pulse) and c.get_zorder() >= 10]
        if (is_wavefield and not is_3d)
        else []
    )
    wave_artists = [a for a in (im_wave, im_fg_3d) if a is not None]
    room_dyn_artists = [
        *wave_artists,
        lc_tails,
        lc_refl_arcs,
        lc_direct_arc,
        lc_spec,
        sc_tips,
        sc_hits,
        sc_mic_pulse,
        *room_overlay_markers,
        *room_overlay_texts,
        room_legend,
    ]
    wv_dyn_artists = [line_wv_active, cursor_wv]
    edc_dyn_artists = [cursor_edc, dot_edc]
    bar_dyn_artists = list(bars)
    bg_full = None
    if use_blit:
        for art in (*room_dyn_artists, *wv_dyn_artists, *edc_dyn_artists, *bar_dyn_artists, hud_text):
            art.set_animated(True)
        fig.canvas.draw()
        bg_full = fig.canvas.copy_from_bbox(fig.bbox)

    # --- Render frames ---
    tail_m = max(diag * (0.048 if is_3d else 0.042), 0.22)
    direct_tail_m = tail_m * (0.55 if is_3d else 0.32)
    flash_m = max(diag * 0.048, 0.24)
    if is_wavefield:
        hit_stride_mask_3d = np.zeros(0, dtype=bool)
        hit_stride_mask = np.zeros(0, dtype=bool)
    elif is_3d:
        assert packed_rays_3d is not None
        shell_stride = max(1, packed_rays_3d.n_rays // 90)
        hit_stride_mask_3d = (
            packed_rays_3d.hit_is_obs | ((packed_rays_3d.hit_ray_idx % shell_stride) == 0)
            if packed_rays_3d.hit_dist.size > 0
            else np.zeros(0, dtype=bool)
        )
    else:
        assert packed_rays is not None
        hit_stride = max(1, packed_rays.n_rays // 60)
        hit_stride_mask = (
            (packed_rays.hit_ray_idx % hit_stride) == 0
            if packed_rays.hit_dist.size > 0
            else np.zeros(0, dtype=bool)
        )
    frames: list[np.ndarray] = []
    preview_idx = int(np.clip(round(preview_fraction * (n_frames - 1)), 0, n_frames - 1))

    for fi, t_now in enumerate(times_s):
        d_now = c * t_now
        t_ms_now = t_now * 1000.0

        # Optional 3D camera sweep when orbit_deg != 0
        if is_3d and abs(float(orbit_deg)) > 1e-3:
            az_now = float(azim) + float(orbit_deg) * (fi / max(n_frames - 1, 1))
            ax_room.view_init(elev=elev, azim=az_now)
            fig.canvas.draw()
            proj_m = ax_room.get_proj()
            vx0, vy0, vw, vh = ax_room.viewLim.bounds
            ax_dyn.set_xlim(vx0, vx0 + vw)
            ax_dyn.set_ylim(vy0, vy0 + vh)
            lo_b, hi_b = scene.bbox[0], scene.bbox[1]
            corners_3d = np.array(
                [[x, y, z] for x in (lo_b[0], hi_b[0]) for y in (lo_b[1], hi_b[1]) for z in (lo_b[2], hi_b[2])],
                dtype=np.float64,
            )
            _, cz = _project_pts_3d(corners_3d, proj_m)
            z_near = float(np.min(cz))
            z_far = float(np.max(cz))
            if is_wavefield and wf_sim is not None and im_wave is not None and im_fg_3d is not None:
                fg_rgba = _render_3d_above_plane_rgba(
                    scene, wf_sim.slice_z, ax_room, figsize=figsize, dpi=dpi, elev=elev, azim=az_now, zoom=0.92
                )
                wf_projector_3d = _WavePlaneProjector3D(
                    wf_sim, proj_m, (vx0, vy0, vw, vh), fg_rgba.shape[1], fg_rgba.shape[0]
                )
                im_wave.set_extent([vx0, vx0 + vw, vy0, vy0 + vh])
                im_fg_3d.set_extent([vx0, vx0 + vw, vy0, vy0 + vh])
                im_fg_3d.set_data(fg_rgba)

        if is_wavefield:
            assert wf_sim is not None and wf_lut is not None and im_wave is not None
            active_bounces = 0
            # Gentle time-varying automatic gain so both initial crest and late diffracted ripples pop
            t_frac = float(t_now / max(t_max, 1e-6))
            agc_scale = (4.4 + 9.2 * (t_frac ** 0.72)) / max(wf_sim.p_ref, 1e-6)
            p_frame = wf_sim.frames[fi]
            if is_3d and wf_projector_3d is not None:
                im_wave.set_data(wf_projector_3d.render_frame(p_frame, wf_lut, agc_scale))
            else:
                im_wave.set_data(field_to_rgba(p_frame, wf_lut, scale=agc_scale, air_mask=wf_sim.air_mask))
        elif is_3d:
            assert packed_rays_3d is not None and proj_m is not None
            state3 = evaluate_packed_wavefront_3d(
                packed_rays_3d, d_now, tail_m=tail_m, direct_tail_m=direct_tail_m
            )
            act = state3.active
            seg = state3.seg
            amp = state3.amp
            order_clamped = np.minimum(seg, 3)
            active_bounces = int(np.count_nonzero(act & (seg >= 1)))

            lc_direct_arc.set_segments([])
            lc_refl_arcs.set_segments([])

            if np.any(act):
                pos_a, z_pos = _project_pts_3d(state3.pos[act], proj_m)
                mid_a, _ = _project_pts_3d(state3.p_mid[act], proj_m)
                back_a, _ = _project_pts_3d(state3.p_back[act], proj_m)
                ord_a = order_clamped[act]
                amp_a = amp[act]
                nearness = np.clip((z_far - z_pos) / max(z_far - z_near, 1e-6), 0.0, 1.0)
                depth_alpha = 0.52 + 0.48 * nearness
                depth_size = 0.68 + 0.58 * nearness

                # Sort back-to-front by camera depth (largest z_proj first)
                sort_idx = np.argsort(-z_pos)
                pos_s = pos_a[sort_idx]
                mid_s = mid_a[sort_idx]
                back_s = back_a[sort_idx]
                ord_s = ord_a[sort_idx]
                amp_s = amp_a[sort_idx]
                da_s = depth_alpha[sort_idx]
                ds_s = depth_size[sort_idx]

                rgb_s = order_rgb[ord_s]
                base_alpha = np.where(ord_s == 0, 0.86, np.clip(0.84 * amp_s, 0.16, 0.86)) * da_s

                back_segs = np.stack([back_s, mid_s], axis=1)
                front_segs = np.stack([mid_s, pos_s], axis=1)
                back_cols = np.empty((len(pos_s), 4), dtype=np.float64)
                back_cols[:, :3] = rgb_s
                back_cols[:, 3] = base_alpha * np.where(ord_s == 0, 0.24, 0.28)
                front_cols = np.empty((len(pos_s), 4), dtype=np.float64)
                front_cols[:, :3] = rgb_s
                front_cols[:, 3] = base_alpha * np.where(ord_s == 0, 0.64, 0.80)
                lc_tails.set_segments(np.concatenate([back_segs, front_segs], axis=0))
                lc_tails.set_color(np.concatenate([back_cols, front_cols], axis=0))

                tip_cols = np.empty((len(pos_s), 4), dtype=np.float64)
                tip_cols[:, :3] = rgb_s
                tip_cols[:, 3] = np.clip(base_alpha * 1.12, 0.18, 0.96)
                tip_sizes = (
                    base_pt_size
                    * ds_s
                    * np.where(ord_s == 0, 1.05, np.clip(0.62 + 0.55 * amp_s, 0.55, 1.15))
                )
                sc_tips.set_offsets(pos_s)
                sc_tips.set_facecolors(tip_cols)
                sc_tips.set_sizes(tip_sizes)
            else:
                lc_tails.set_segments([])
                sc_tips.set_offsets(np.zeros((0, 2)))

            # 3D object & wall impact ripples (highlight furniture/object bounces crisply!)
            if packed_rays_3d.hit_dist.size > 0:
                dd = d_now - packed_rays_3d.hit_dist
                h_mask = hit_stride_mask_3d & (dd >= 0.0) & (dd <= flash_m)
                if np.any(h_mask):
                    h_frac = dd[h_mask] / flash_m
                    h_amp = np.clip(packed_rays_3d.hit_amp[h_mask], 0.35, 1.0)
                    h_obs = packed_rays_3d.hit_is_obs[h_mask]
                    h_xy, h_z = _project_pts_3d(packed_rays_3d.hit_xyz[h_mask], proj_m)
                    h_near = np.clip((z_far - h_z) / max(z_far - z_near, 1e-6), 0.0, 1.0)
                    h_cols = np.empty((h_frac.shape[0], 4), dtype=np.float64)
                    h_cols[:, :3] = np.where(h_obs[:, None], obs_hit_rgb[None, :], hit_rgb[None, :])
                    h_cols[:, 3] = (
                        ((1.0 - h_frac) ** 1.35)
                        * np.where(h_obs, 0.92, 0.62)
                        * h_amp
                        * (0.55 + 0.45 * h_near)
                    )
                    h_sizes = np.where(h_obs, 16.0 + 62.0 * h_frac, 11.0 + 44.0 * h_frac) * (0.72 + 0.50 * h_near)
                    sc_hits.set_offsets(h_xy)
                    sc_hits.set_sizes(h_sizes)
                    sc_hits.set_edgecolors(h_cols)
                else:
                    sc_hits.set_offsets(np.zeros((0, 2)))
            else:
                sc_hits.set_offsets(np.zeros((0, 2)))
        else:
            assert packed_rays is not None
            # 1. Vectorized 2D wavefront particles, tapered trails, and coherent arcs
            state = evaluate_packed_wavefront(
                packed_rays, d_now, tail_m=tail_m, direct_tail_m=direct_tail_m
            )
            act = state.active
            seg = state.seg
            pos = state.pos
            p_mid = state.p_mid
            p_back = state.p_back
            amp = state.amp
            cid = state.chain_id
            order_clamped = np.minimum(seg, 3)

            refl_mask = act & (seg >= 1)
            direct_mask = act & (seg == 0)
            active_bounces = int(np.count_nonzero(refl_mask))

            # Tapered 2-segment micro-trails (reflected waves + subtle direct wake)
            tail_seg_chunks: list[np.ndarray] = []
            tail_col_chunks: list[np.ndarray] = []
            if np.any(direct_mask):
                d_segs = np.stack([p_mid[direct_mask], pos[direct_mask]], axis=1)
                d_cols = np.empty((d_segs.shape[0], 4), dtype=np.float64)
                d_cols[:, :3] = order_rgb[0]
                d_cols[:, 3] = 0.16
                tail_seg_chunks.append(d_segs)
                tail_col_chunks.append(d_cols)
            if active_bounces > 0:
                r_p0 = p_back[refl_mask]
                r_pm = p_mid[refl_mask]
                r_p1 = pos[refl_mask]
                r_rgb = order_rgb[order_clamped[refl_mask]]
                r_alpha = np.clip(0.80 * amp[refl_mask], 0.14, 0.84)

                back_segs = np.stack([r_p0, r_pm], axis=1)
                front_segs = np.stack([r_pm, r_p1], axis=1)
                back_cols = np.empty((active_bounces, 4), dtype=np.float64)
                back_cols[:, :3] = r_rgb
                back_cols[:, 3] = r_alpha * 0.32
                front_cols = np.empty((active_bounces, 4), dtype=np.float64)
                front_cols[:, :3] = r_rgb
                front_cols[:, 3] = r_alpha * 0.82
                tail_seg_chunks.extend([back_segs, front_segs])
                tail_col_chunks.extend([back_cols, front_cols])

            if tail_seg_chunks:
                lc_tails.set_segments(np.concatenate(tail_seg_chunks, axis=0))
                lc_tails.set_color(np.concatenate(tail_col_chunks, axis=0))
            else:
                lc_tails.set_segments([])

            # Stitch consecutive rays into continuous direct and reflected wavefront arcs
            n_r = packed_rays.n_rays
            if n_r >= 2 and d_now > 1e-4:
                pos_next = np.roll(pos, -1, axis=0)
                act_pair = act & np.roll(act, -1)
                same_seg = seg == np.roll(seg, -1)
                pair_dist = np.linalg.norm(pos_next - pos, axis=1)
                max_arc_gap = max(2.0 * math.pi * d_now / max(n_r, 8) * 2.35, 0.22)
                close_pair = pair_dist <= max_arc_gap

                dir_arc_mask = act_pair & (seg == 0) & same_seg & close_pair
                if np.any(dir_arc_mask):
                    lc_direct_arc.set_segments(np.stack([pos[dir_arc_mask], pos_next[dir_arc_mask]], axis=1))
                else:
                    lc_direct_arc.set_segments([])

                if reflected_arcs:
                    same_chain = cid == np.roll(cid, -1)
                    refl_arc_mask = act_pair & same_seg & same_chain & close_pair & ((seg == 1) | (seg == 2))
                    if np.any(refl_arc_mask):
                        ra_segs = np.stack([pos[refl_arc_mask], pos_next[refl_arc_mask]], axis=1)
                        ra_ord = seg[refl_arc_mask]
                        ra_amp = 0.5 * (amp[refl_arc_mask] + np.roll(amp, -1)[refl_arc_mask])
                        ra_cols = np.empty((ra_segs.shape[0], 4), dtype=np.float64)
                        ra_cols[:, :3] = order_rgb[ra_ord]
                        ra_scale = np.where(ra_ord == 1, 0.64, 0.46)
                        ra_cols[:, 3] = np.clip(ra_scale * ra_amp, 0.14, 0.72)
                        ra_lws = np.where(ra_ord == 1, 1.35, 0.95)
                        lc_refl_arcs.set_segments(ra_segs)
                        lc_refl_arcs.set_color(ra_cols)
                        lc_refl_arcs.set_linewidths(ra_lws)
                    else:
                        lc_refl_arcs.set_segments([])
                else:
                    lc_refl_arcs.set_segments([])
            else:
                lc_direct_arc.set_segments([])
                lc_refl_arcs.set_segments([])

            # Fine moving micro-particles on all active wavefronts (direct + reflected)
            if np.any(act):
                tip_pos = pos[act]
                tip_ord = order_clamped[act]
                tip_amp = amp[act]
                tip_cols = np.empty((tip_pos.shape[0], 4), dtype=np.float64)
                tip_cols[:, :3] = order_rgb[tip_ord]
                tip_cols[:, 3] = np.where(
                    tip_ord == 0,
                    0.90,
                    np.clip(0.88 * tip_amp + 0.10, 0.22, 0.96),
                )
                tip_sizes = np.where(
                    tip_ord == 0,
                    base_pt_size * 0.78,
                    base_pt_size * np.clip(0.60 + 0.55 * tip_amp, 0.55, 1.15),
                )
                sc_tips.set_offsets(tip_pos)
                sc_tips.set_facecolors(tip_cols)
                sc_tips.set_sizes(tip_sizes)
            else:
                sc_tips.set_offsets(np.zeros((0, 2)))

            # Smoothly fading wall-impact ripple rings
            if packed_rays.hit_dist.size > 0:
                dd = d_now - packed_rays.hit_dist
                h_mask = hit_stride_mask & (dd >= 0.0) & (dd <= flash_m)
                if np.any(h_mask):
                    h_frac = dd[h_mask] / flash_m
                    h_amp = np.clip(packed_rays.hit_amp[h_mask], 0.35, 1.0)
                    h_cols = np.empty((h_frac.shape[0], 4), dtype=np.float64)
                    h_cols[:, :3] = hit_rgb
                    h_cols[:, 3] = ((1.0 - h_frac) ** 1.4) * 0.86 * h_amp
                    sc_hits.set_offsets(packed_rays.hit_xy[h_mask])
                    sc_hits.set_sizes(14.0 + 58.0 * h_frac)
                    sc_hits.set_edgecolors(h_cols)
                else:
                    sc_hits.set_offsets(np.zeros((0, 2)))
            else:
                sc_hits.set_offsets(np.zeros((0, 2)))

        # 2. Progressive specular paths (direct + 1st order to M1)
        spec_segs: list[np.ndarray] = []
        spec_cols: list[tuple[float, float, float, float]] = []
        if d_now > 1e-4:
            for p_order, pts_raw, cum, (r, g, b) in m0_spec_packed:
                d_clamped = min(d_now, float(cum[-1]))
                al = 0.85 if p_order == 0 else (0.60 if d_now >= cum[-1] else 0.78)
                pts2 = _project_pts_3d(pts_raw, proj_m)[0] if (is_3d and proj_m is not None) else pts_raw
                for k in range(len(pts2) - 1):
                    if d_clamped <= cum[k]:
                        break
                    p0 = pts2[k]
                    p1_full = pts2[k + 1]
                    if d_clamped >= cum[k + 1]:
                        p1 = p1_full
                    else:
                        frac = (d_clamped - cum[k]) / max(cum[k + 1] - cum[k], 1e-9)
                        p1 = p0 + frac * (p1_full - p0)
                    spec_segs.append(np.array([p0, p1]))
                    spec_cols.append((r, g, b, al))
        lc_spec.set_segments(spec_segs)
        if spec_cols:
            lc_spec.set_color(spec_cols)

        # 3. Mic arrival pulse rings (smooth alpha fade-out)
        pulse_pts_raw = []
        pulse_sz = []
        pulse_cols = []
        arrived_mics = 0
        for p in direct_paths:
            dt = t_now - p.arrival_time_s
            if dt >= 0.0:
                arrived_mics += 1
                if dt <= 0.015:
                    frac = dt / 0.015
                    mp = scene.mics.positions[p.mic_idx]
                    pulse_pts_raw.append(mp if is_3d else (mp[ax0], mp[ax1]))
                    pulse_sz.append(40.0 + 195.0 * frac)
                    pulse_cols.append((mic_rgb[0], mic_rgb[1], mic_rgb[2], ((1.0 - frac) ** 1.2) * 0.92))
        if pulse_pts_raw:
            if is_3d and proj_m is not None:
                p_xy, _ = _project_pts_3d(np.asarray(pulse_pts_raw, dtype=np.float64), proj_m)
            else:
                p_xy = np.asarray(pulse_pts_raw, dtype=np.float64)
            sc_mic_pulse.set_offsets(p_xy)
            sc_mic_pulse.set_sizes(np.asarray(pulse_sz, dtype=np.float64))
            sc_mic_pulse.set_edgecolors(np.asarray(pulse_cols, dtype=np.float64))
        else:
            sc_mic_pulse.set_offsets(np.zeros((0, 2)))

        # 4. Synced RIR waveform + EDC + Per-Mic energy bars
        mask_wv = t_disp_ms <= t_ms_now
        if np.any(mask_wv):
            line_wv_active.set_data(t_disp_ms[mask_wv], rir_ds[0, mask_wv])
        else:
            line_wv_active.set_data([], [])
        cursor_wv.set_xdata([t_ms_now, t_ms_now])
        cursor_edc.set_xdata([t_ms_now, t_ms_now])

        # EDC dot interpolation
        if len(edc_t_disp_ms) > 1 and t_ms_now >= edc_t_disp_ms[0]:
            edc_y = float(np.interp(t_ms_now, edc_t_disp_ms, metrics.edc_db[0]))
            dot_edc.set_data([t_ms_now], [edc_y])
        else:
            dot_edc.set_data([t_ms_now], [0.0])

        # Per-mic energy bars at current time
        idx_t = int(np.clip(np.searchsorted(t_disp_ms, t_ms_now), 0, len(t_disp_ms) - 1))
        for m in range(n_show_mics):
            val = float(mic_env[m, idx_t]) if t_ms_now >= t_disp_ms[0] else 0.0
            bars[m].set_width(val)
            bars[m].set_color(ORDER_COLORS[0] if val > 0.55 else ROLE_COLORS["mic"])

        if is_wavefield and wf_sim is not None:
            hud_text.set_text(
                f"t = {t_ms_now:5.1f} ms  |  r = {format_distance(d_now):>6s}  |  "
                f"mics arrived: {arrived_mics}/{scene.mics.count}  |  z = {wf_sim.slice_z:.2f} m"
            )
        else:
            hud_text.set_text(
                f"t = {t_ms_now:5.1f} ms  |  r = {format_distance(d_now):>6s}  |  "
                f"mics arrived: {arrived_mics}/{scene.mics.count}  |  refl rays: {active_bounces:3d}"
            )

        if use_blit and bg_full is not None:
            fig.canvas.restore_region(bg_full)
            for art in room_dyn_artists:
                ax_dyn.draw_artist(art)
            for art in wv_dyn_artists:
                ax_wv.draw_artist(art)
            for art in edc_dyn_artists:
                ax_edc.draw_artist(art)
            for art in bar_dyn_artists:
                ax_bar.draw_artist(art)
            fig.draw_artist(hud_text)
            frame_rgb = _canvas_to_rgb(fig)
        else:
            frame_rgb = _fig_to_rgb(fig)
        frames.append(frame_rgb)
        if preview_out is not None and fi == preview_idx:
            p_path = Path(preview_out)
            p_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(frame_rgb).save(p_path)

    plt.close(fig)
    return _save_video_or_gif(frames, out_path, fps=fps)


# ---------------------------------------------------------------------------
# Public API: animate_orbit
# ---------------------------------------------------------------------------

def animate_orbit(
    env: Any,
    out: str | Path,
    *,
    source_idx: int = 0,
    n_frames: int = 72,
    fps: int = 24,
    elev_base: float = 25.0,
    elev_swing: float = 6.0,
    start_azim: float = -55.0,
    show_paths: bool = True,
    dpi: int = 100,
    figsize: tuple[float, float] = (11.2, 6.8),
    title: str | None = None,
    npz_path: str | Path | None = None,
    preview_out: str | Path | None = None,
    preview_fraction: float = 0.25,
) -> Path:
    """Render a smooth 360° 3D architectural turntable animation (MP4 or GIF).

    Dynamically applies smart front-wall cutaway on every frame so interior
    obstacles, robot chassis, microphones, sources, and specular paths remain
    100% unobstructed from every viewing angle!
    """
    scene = normalize_scene(env, npz_path=npz_path, title=title)
    out_path = Path(out)
    paths = trace_specular_paths(scene, source_idx=source_idx, max_order=1) if show_paths else []

    # Summary HUD stats
    dims = scene.dims
    rt_val: float | None = None
    if scene.rirs is not None:
        if scene.rirs.rt60_reported is not None:
            rt_val = scene.rirs.rt60_reported
        else:
            m = compute_acoustic_metrics(scene.rirs.primary[:1], scene.rirs.fs)
            rt_val = m.rt60_s
    if rt_val is None:
        rt_val = sabine_rt60_estimate(scene)

    pills = [
        f"{dims[0]:.1f}×{dims[1]:.1f}×{dims[2]:.1f} m",
        f"{scene.volume_m3:.0f} m³",
        f"{scene.mics.count} mic{'s' if scene.mics.count != 1 else ''}",
    ]
    non_robot_obs = [o for o in scene.obstacles if o.kind not in ("robot_chassis", "robot_turret")]
    if non_robot_obs:
        n_ob = len(non_robot_obs)
        pills.append(f"{n_ob} obstacle{'s' if n_ob != 1 else ''}")
    if rt_val is not None:
        pills.append(f"RT60 {rt_val:.2f} s")

    fig = plt.figure(figsize=figsize, dpi=dpi, facecolor=THEME["fig_bg"])
    base_title = scene.title if len(scene.title) <= 38 else scene.title[:35] + "..."
    fig.text(
        0.025, 0.965, f"{base_title} — 3D Orbit",
        fontsize=13.0, fontweight="bold", color=THEME["ink"], va="top", ha="left",
    )
    fig.text(
        0.025, 0.928, scene.subtitle,
        fontsize=8.6, color=THEME["ink_muted"], va="top", ha="left",
    )
    fig.text(
        0.975, 0.960, "  ·  ".join(pills),
        fontsize=8.0, fontweight="bold", color=THEME["accent_dark"], va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.32", fc=THEME["badge_bg"], ec=THEME["badge_border"], lw=0.8),
    )
    angle_text = fig.text(
        0.975, 0.032, "",
        fontsize=8.2, family="monospace", color=THEME["ink_muted"], va="bottom", ha="right",
    )

    # Absorption colorbar bottom-left
    cax = fig.add_axes([0.04, 0.042, 0.22, 0.018])
    sm = plt.cm.ScalarMappable(cmap=ABSORPTION_CMAP, norm=plt.Normalize(0.0, 1.0))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([0.0, 0.5, 1.0])
    cb.set_ticklabels(["0.0 reflective", "0.5 medium", "1.0 open"], fontsize=7.2, color=THEME["ink_muted"])
    cb.ax.tick_params(colors=THEME["ink_muted"], labelsize=7.2)
    cb.ax.set_title("Wall absorption α (auto-cutaway active)", fontsize=7.5, color=THEME["ink_muted"], pad=2.5)
    cb.outline.set_edgecolor(THEME["panel_border"])

    ax = fig.add_axes([0.04, 0.11, 0.92, 0.77], projection="3d")
    z_tall = dims[2] / max(dims[0], dims[1], 1e-6)
    orbit_zoom = 0.80 if z_tall > 1.15 else 0.96

    frames: list[np.ndarray] = []
    preview_idx = int(np.clip(round(preview_fraction * (n_frames - 1)), 0, n_frames - 1))

    for fi in range(n_frames):
        theta = 2.0 * math.pi * fi / float(n_frames)
        az = start_azim + 360.0 * fi / float(n_frames)
        el = elev_base + elev_swing * math.sin(theta)

        ax.cla()
        draw_3d_room(
            ax, scene, elev=el, azim=az, paths=paths,
            max_paths_drawn=8, cutaway=True, show_stems=True, show_title=False,
            zoom=orbit_zoom,
        )
        ax.set_facecolor(THEME["fig_bg"])
        angle_text.set_text(f"Azim {az % 360:5.1f}°  |  Elev {el:4.1f}°")
        frame_rgb = _fig_to_rgb(fig)
        frames.append(frame_rgb)
        if preview_out is not None and fi == preview_idx:
            p_path = Path(preview_out)
            p_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(frame_rgb).save(p_path)

    plt.close(fig)
    return _save_video_or_gif(frames, out_path, fps=fps)
