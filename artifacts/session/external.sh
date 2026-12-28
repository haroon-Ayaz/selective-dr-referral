set -euo pipefail
d=/workspace/dr2/archives
mkdir -p "$d/messidor" "$d/aptos"
curl --retry 2 -fsSL 'https://api.kaggle.com/v1/datasets/download/google-brain/messidor2-dr-grades' -o "$d/messidor/labels.zip" &
a=$!
curl --retry 2 -fsSL 'https://api.kaggle.com/v1/datasets/download/mariaherrerot/messidor2preprocess' -o "$d/messidor/preprocessed.zip" &
b=$!
curl --retry 2 -fsSL 'https://huggingface.co/datasets/MahsaTorki/APTOS-2019_dataset/resolve/main/APTOS%202019.zip' -o "$d/aptos/public.zip" &
c=$!
wait "$a"; wait "$b"
MESSIDOR_LABELS_INCLUDED=1 python -m dr2 fetch messidor
echo "Messidor files extracted"
wait "$c"
echo 'ffdf1300357080f0d493d2bdb2857511fedd827e6ee4021a8c4966459ac874dc  /workspace/dr2/archives/aptos/public.zip' | sha256sum -c -
python -m dr2 fetch aptos
echo "APTOS extracted"
