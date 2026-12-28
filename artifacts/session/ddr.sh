set -eu
archive=/workspace/dr2/archives/ddr/lesions.zip
curl -fsSL --retry 2 --max-time 420 https://codeload.github.com/ress4859/DDR_dataset_lesion_segmentation_detection/zip/627f219d7a6629dbff53e880935257fc7eb3dd20 -o "$archive"
python -m dr2 fetch ddr
python -m dr2 prepare ddr --workers 0
