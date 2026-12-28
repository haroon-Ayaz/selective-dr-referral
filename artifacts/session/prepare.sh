set -eu
7z x -y /workspace/dr2/archives/mmrdr/MMRDR.zip.001 -o/workspace/dr2/raw/mmrdr 'MMRDR-CFP/*'
test -s /workspace/dr2/raw/mmrdr/MMRDR-CFP/FP.csv
touch /workspace/dr2/raw/mmrdr/.complete
python -m dr2 prepare mmrdr --workers 15
python -m dr2 verify retfound e2 dino effnet
