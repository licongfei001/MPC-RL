"""Encode offscreen MuJoCo frames at the evaluation's control rate."""

import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


def find_ffmpeg():
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        return get_ffmpeg_exe()
    except (ImportError, RuntimeError) as error:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("--record-video requires FFmpeg on PATH or the imageio-ffmpeg package") from error
        return ffmpeg


@contextmanager
def record_evaluation(ffmpeg, model, path, control_dt):
    import mujoco

    # YUV420 requires even dimensions. Stay within the scene's offscreen buffer.
    width = min(640, model.vis.global_.offwidth) // 2 * 2
    height = min(480, model.vis.global_.offheight) // 2 * 2
    if min(width, height) < 2:
        raise ValueError("Video recording needs a MuJoCo offscreen framebuffer of at least 2x2 pixels")
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.distance = 2.2
    camera.elevation = -20

    # Publish the MP4 only after FFmpeg has written its trailer successfully.
    with TemporaryDirectory(prefix=".sim2sim-video-", dir=path.parent) as temporary:
        encoded = Path(temporary).resolve() / "video.mp4"
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
            "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
            "-framerate", f"{1 / control_dt:.9g}", "-i", "pipe:0", "-an",
            "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(encoded),
        ]
        has_frames = False
        with mujoco.Renderer(model, width=width, height=height) as renderer:
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                def record_frame(data, position):
                    nonlocal has_frames
                    camera.lookat[:] = position
                    renderer.update_scene(data, camera=camera)
                    try:
                        encoder.stdin.write(renderer.render().tobytes())
                    except BrokenPipeError as error:
                        raise RuntimeError(f"FFmpeg stopped while recording {path}") from error
                    has_frames = True

                yield record_frame
        if encoder.returncode:
            raise RuntimeError(f"FFmpeg exited with status {encoder.returncode} while recording {path}")
        if has_frames:
            encoded.replace(path)
