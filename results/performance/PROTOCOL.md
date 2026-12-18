# Phase 2 inference benchmark

We timed B0, B1, P1, P2 and P3 with the locked MOT17 configuration.
The machine used Windows, an AMD Ryzen 5 7535HS, an NVIDIA RTX 4060
Laptop GPU with 8 GB of VRAM and driver 591.86. Model and library
versions are recorded in [the locked input configuration](../association/test_inputs.json).

Each run starts a fresh process. Each tracker starts at the first frame
of the held-out half of MOT17-02, 04 and 05. The first 20 frames of each
sequence warm up inference and tracker state. The following 80 frames are
timed. Three repeats give 720 frame measurements per method. The second
repeat reverses method order. Each run reads the same JPEG files, and
the summary script checks frame order and detection counts.

Disk-to-tracks latency covers JPEG read and decode, single-frame YOLO
inference with preprocessing and NMS, OSNet crop processing and feature
extraction when enabled, and tracker update. CUDA synchronization at the
model boundaries ensures timers include completed GPU work and transfers.
Model startup, overlay rendering and video encoding are outside the
timed interval. Files may be served from the OS cache. These are
synchronized serial timings on three MOT17 excerpts.

FPS is total measured frames divided by total measured duration.
The repeat minimum and maximum are descriptive. P95 is computed over
all timed frames of a method. GPU memory reports the peak PyTorch CUDA
allocator usage after warmup, including live model allocations. Allocated
and reserved memory are reported separately.

The stage table measures all association and track updates together.
Comparing P1 and P2 against B1 estimates the change in tracking cost
for each module. Changed track counts can also affect this difference.
The accuracy–speed chart uses the full previously evaluated MOT17 test
split for HOTA and the three benchmark excerpts for speed.
