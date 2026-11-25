"""Unchanged native review-video encoder shared by response initialization."""
import imageio.v2 as imageio

def save_video(video, path, fps):
    frames = video.detach().float().clamp(-1, 1).add(1).mul(127.5).permute(1, 2, 3, 0).round().byte().cpu().numpy()
    imageio.mimwrite(path, list(frames), fps=fps, quality=8)
