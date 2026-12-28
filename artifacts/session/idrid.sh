set -eu
curl -fLsS --retry 3 --max-time 420 'https://huggingface.co/datasets/MahsaTorki/IDRiD_Dataset/resolve/main/A.Segmentation.zip' -o A.zip &
a=$!
curl -fLsS --retry 3 --max-time 420 'https://huggingface.co/datasets/MahsaTorki/IDRiD_Dataset/resolve/main/B.Disease_Grading.zip' -o B.zip &
b=$!
wait $a; wait $b
echo 'bdf5cd10b8b14d62e1178dda245cff60  A.zip
b9239a4b956021a1cf0225522f11f58f  B.zip' | md5sum -c -
cd /workspace/dr-paper-2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m dr2 fetch idrid
python -m dr2 prepare idrid --workers 8
python -m dr2 prepare idrid_masks --workers 0
