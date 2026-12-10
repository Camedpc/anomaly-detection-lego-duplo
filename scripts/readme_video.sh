#!/usr/bin/env bash
# Make a small copy of the presentation video for the GitHub README (GitHub attachments: 10 MB at most).
#
#   scripts/readme_video.sh IN.mp4 OUT.mp4 [TARGET_MB=9.3 (decimal MB)] [WIDTH=1280]
#
# H.264 two-pass at the bitrate that fits TARGET_MB, AAC 96 kb/s, +faststart (plays while downloading).
# Uses `ffmpeg` from the PATH, or the one bundled with the Python package imageio-ffmpeg (pip install imageio-ffmpeg).
set -euo pipefail
in=${1:?input video}; out=${2:?output video}; target_mb=${3:-9.3}; width=${4:-1280}
FF=${FFMPEG:-$(command -v ffmpeg || python -c "import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())")}
# duration in seconds, read from ffmpeg's own report
dur=$("$FF" -hide_banner -i "$in" 2>&1 | sed -n 's/.*Duration: \([0-9]*\):\([0-9]*\):\([0-9.]*\).*/\1 \2 \3/p' | awk '{print $1*3600+$2*60+$3}' || true)  # ffmpeg -i alone exits 1
audio_k=96
video_k=$(awk -v mb="$target_mb" -v d="$dur" -v a="$audio_k" 'BEGIN{printf "%d", mb*8*1000/d - a - 8}')
echo "duration ${dur}s -> video ${video_k} kb/s, audio ${audio_k} kb/s, width ${width}"
log=$(mktemp -d)/pass
vf="scale=${width}:-2:flags=lanczos"
"$FF" -hide_banner -loglevel error -y -i "$in" -vf "$vf" -c:v libx264 -preset slow -b:v "${video_k}k" -pass 1 -passlogfile "$log" -an -f null -
"$FF" -hide_banner -loglevel error -y -i "$in" -vf "$vf" -c:v libx264 -preset slow -b:v "${video_k}k" -pass 2 -passlogfile "$log" \
  -pix_fmt yuv420p -profile:v high -c:a aac -b:a "${audio_k}k" -movflags +faststart "$out"
rm -f "$log"*
ls -l "$out" | awk '{printf "%s: %.2f MB\n", $NF, $5/1000000}'
