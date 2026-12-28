# IQN replay renditions

All three variants originate from `../iqn-33.995.mp4`. The 2,052 video frames and 60 fps timeline are preserved; the clip is 34.2 seconds. Each variant is H.264 / yuv420p with AAC stereo, 1-second closed GOPs and independently decodable fMP4 HLS segments. `master.m3u8` advertises the measured peak and mean bitrates, rather than the encoder target alone.

The 360p and 720p progressive MP4 files use fast-start metadata and remain available as range-request fallbacks and for the decision inspector. The 1080p variant is streamed only. The original source and legacy HLS URLs remain intact for old links. Regenerate all renditions from the original synchronized recording, not from an already compressed variant. Do not change the frame rate, trim or offset the footage without updating the decision/telemetry mapping.
