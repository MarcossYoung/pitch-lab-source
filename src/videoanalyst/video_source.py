"""Open a video whose first picture is a known frame of a longer one.

A packaged segment (a stream copy cut at a keyframe) starts at some frame K of the full video, while anchors, ingest samples and the camera
chain are numbered in full-video frames. With `first_frame=K` every seek and frame position is translated, so callers keep using full-video
numbers. The default, 0, returns the plain cv2.VideoCapture: nothing changes for an ordinary video.

Only use it for a segment whose decoded pictures were verified against the original (scripts/package_gpu_test.py does that).
"""
from __future__ import annotations


class OffsetCapture:
    def __init__(self, capture, first_frame, cv2):
        self._capture, self._first, self._cv2 = capture, int(first_frame), cv2

    def set(self, prop, value):
        if prop != self._cv2.CAP_PROP_POS_FRAMES:
            return self._capture.set(prop, value)
        if value < self._first:
            raise RuntimeError(f"frame {value} is before this segment, which starts at full-video frame {self._first}")
        return self._capture.set(prop, value - self._first)

    def get(self, prop):
        value = self._capture.get(prop)
        return value + self._first if prop == self._cv2.CAP_PROP_POS_FRAMES else value

    def __getattr__(self, name):
        return getattr(self._capture, name)


def open_video(cv2, video, first_frame=0):
    """`cv2` is passed in so that a caller's own (possibly instrumented) module is used. Check isOpened() on the result.

    An offset capture is positioned only by seeking: seek to a frame before the first read, as every pipeline reader does."""
    if first_frame < 0:
        raise ValueError("video_first_frame must not be negative")
    capture = cv2.VideoCapture(str(video))
    return OffsetCapture(capture, first_frame, cv2) if first_frame else capture
