"""Acquire only the public synchronized second dataset with per-file hashes."""
from pathlib import Path
import argparse,concurrent.futures,hashlib,json,time
import requests
from data import ROOT

def fetch_one(item,raw):
    folder,record=item
    dest=raw/folder/record['filename'];dest.parent.mkdir(parents=True,exist_ok=True)
    details=record['content_details'];expected=details['sha256_hash']
    def good(path):
        if not path.exists() or path.stat().st_size!=record['size']:return False
        with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()==expected
    if good(dest):return str(dest.name)
    if dest.exists():raise ValueError('Existing external file checksum mismatch: '+str(dest))
    temp=dest.with_suffix('.download.partial')
    for attempt in range(3):
        try:
            with requests.get(details['download_url'],stream=True,timeout=(30,120)) as response:
                response.raise_for_status()
                with temp.open('wb') as stream:
                    for chunk in response.iter_content(4*1024*1024):stream.write(chunk)
            if not good(temp):raise ValueError('Downloaded external checksum mismatch: '+str(dest))
            temp.replace(dest);return str(dest.name)
        except Exception:
            if attempt==2:raise
            time.sleep(1)

def main():
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,default=ROOT/'data/external-raw')
    p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    inventory=json.loads((ROOT/'data/external-inventory.json').read_text(encoding='utf-8'))
    jobs=[(folder,r) for folder,records in inventory.items() for r in records]
    assert len(jobs)==81
    begun=time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures=[executor.submit(fetch_one,j,args.raw) for j in jobs]
        for i,future in enumerate(concurrent.futures.as_completed(futures)):
            print('Verified',i+1,'/81',future.result(),f'{time.time()-begun:.1f}s',flush=True)
    (ROOT/'results/external-download-verification.json').write_text(json.dumps({'files_verified':81,'bytes':sum(j[1]['size'] for j in jobs),'raw_root':str(args.raw.resolve()),'sha256_checked':True},indent=2))

if __name__=='__main__':main()
