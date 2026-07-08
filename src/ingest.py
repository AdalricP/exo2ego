"""
Ingest stage: sample frames, detect camera topology.
Output: frames/ directory with sampled images, metadata.json with video info.
"""
import json
import os
from pathlib import Path
from src.utils import status_banner, print_status, get_video_info, sample_frames, save_frames, ensure_dir

def detect_camera_topology(frame_count: int, metadata: dict = None) -> dict:
    """
    Heuristic to detect single-camera vs. multi-view input.
    For now, assume single-camera (monocular fallback path).
    Future: analyze frame patterns, look for rig metadata.
    """
    return {
        'type': 'single-camera',
        'num_cameras': 1,
        'note': 'Monocular fallback; no parallax. Will use Depth-Anything-V2.'
    }

def ingest(input_video: str, output_dir: str = 'out', stride: int = 4, max_frames: int = 50):
    """
    Sample frames from input video and detect camera topology.
    """
    status_banner('INGEST', f'Input: {input_video}')

    # Get video metadata
    video_info = get_video_info(input_video)
    print_status('FPS', f"{video_info['fps']:.1f}")
    print_status('Total frames', f"{video_info['frame_count']}")
    print_status('Resolution', f"{video_info['width']}x{video_info['height']}")

    # Sample frames
    print_status('Frame stride', f"{stride}")
    print_status('Max frames to sample', f"{max_frames}")
    frames = sample_frames(input_video, stride=stride, max_frames=max_frames)
    print_status('Sampled frames', f"{len(frames)}")

    # Save frames
    frames_dir = os.path.join(output_dir, 'frames')
    save_frames(frames, frames_dir)
    print_status('Saved to', frames_dir)

    # Detect topology
    topology = detect_camera_topology(len(frames), video_info)
    print_status('Camera topology', topology['type'])
    print_status('Note', topology['note'])

    # Observability gate — can this clip even yield a faithful ego view?
    # (runtime counterpart of proofs/Exo2Ego/Identifiability.lean)
    from src.observability import assess
    obsv = assess(frames)

    # Save metadata
    metadata = {
        'input_video': input_video,
        'video_info': video_info,
        'sampled_frames': len(frames),
        'frame_stride': stride,
        'camera_topology': topology,
        'observability': {
            'verdict': obsv.verdict, 'theorem': obsv.theorem,
            'parallax_px': obsv.parallax_px, 'face_visible': obsv.face_visible,
            'face_frac': obsv.face_frac, 'scale_cue': obsv.scale_cue,
            'reasons': obsv.reasons,
        },
        'frames_dir': frames_dir,
    }

    metadata_path = os.path.join(output_dir, 'ingest_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print_status('Metadata saved to', metadata_path)

    return metadata, frames

if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print("Usage: python -m src.ingest <input_video> [output_dir] [stride] [max_frames]")
        sys.exit(1)

    input_video = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else 'out'
    stride = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    max_frames = int(sys.argv[4]) if len(sys.argv) > 4 else 50

    ingest(input_video, output_dir, stride, max_frames)
