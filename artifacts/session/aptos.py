from pathlib import Path
import zipfile,csv,io
root=Path('/workspace/dr2')
d=root/'raw/aptos'
with zipfile.ZipFile(root/'archives/aptos/public.zip') as archive:
 records=[]
 for name in ('train_1.csv','valid.csv','test.csv'):
  records.extend(csv.DictReader(io.StringIO(archive.read(name).decode('utf-8-sig'))))
 assert len(records)==len(set(r['id_code'] for r in records))==3662
 for name in archive.namelist():
  if name.startswith('test_images/') and name.endswith('.png') and '..' not in Path(name).parts:
   archive.extract(name,d)
 with (d/'train.csv').open('w') as f:
  writer=csv.DictWriter(f,fieldnames=['id_code','diagnosis'])
  writer.writeheader()
  writer.writerows(records)
