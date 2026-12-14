"""Download FSDD or generate a small, explicitly synthetic offline demo."""
import argparse, json, shutil, subprocess, tempfile, urllib.request, zipfile
from pathlib import Path
from audio_pca import ROOT, SR, read_audio
from scipy.io import wavfile
import numpy as np
URL='https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/refs/heads/master'
WORDS='zero one two three four five six seven eight nine'.split()
VOICES=['en-us+m1','en-us+f2','en+m3','en-sc+m2','en-us+m4','en+f3']

def demo(dest):
    exe=shutil.which('espeak') or shutil.which('espeak-ng')
    if not exe: raise SystemExit('eSpeak is needed to regenerate the demo; the archive includes generated WAVs.')
    dest.mkdir(parents=True,exist_ok=True); rng=np.random.default_rng(2026)
    with tempfile.TemporaryDirectory() as tmp:
        for i,voice in enumerate(VOICES):
            for digit,word in enumerate(WORDS):
                for rep in range(6):
                    src=Path(tmp)/'tmp.wav'; speed=int(rng.integers(125,185)); pitch=int(rng.integers(35,66))
                    subprocess.run([exe,'-v',voice,'-s',str(speed),'-p',str(pitch),'-w',str(src),word],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                    a=read_audio(src); active=np.flatnonzero(np.abs(a)>.008)
                    if len(active): a=a[max(0,active[0]-80):min(len(a),active[-1]+81)]
                    a=a/max(np.max(np.abs(a)),1e-9)*rng.uniform(.5,.85); a=np.pad(a,(int(rng.integers(40,160)),int(rng.integers(40,160))))
                    wavfile.write(dest/f'{digit}_synth{i}_{rep}.wav',SR,np.round(np.clip(a,-1,1)*32767).astype(np.int16))
    (dest/'PROVENANCE.json').write_text(json.dumps({'source':'Synthetic eSpeak text-to-speech, NOT real human recordings or FSDD','voices':VOICES,'seed':2026,'recordings_per_voice_digit':6},indent=2))
    print(f'Generated 360 synthetic clips in {dest}')

def fsdd(dest):
    dest.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        z=Path(tmp)/'fsdd.zip'; print(f'Downloading {URL}',flush=True); urllib.request.urlretrieve(URL,z)
        with zipfile.ZipFile(z) as f:
            names=[n for n in f.namelist() if '/recordings/' in n and n.endswith('.wav')]
            if not names: raise RuntimeError('Archive has no recordings')
            for name in names: (dest/Path(name).name).write_bytes(f.read(name))
            for name in f.namelist():
                if Path(name).name in ('LICENSE','LICENSE.md','README.md') and name.count('/')==1: (dest/Path(name).name).write_bytes(f.read(name))
    (dest/'PROVENANCE.json').write_text(json.dumps({'source':URL,'recordings':len(names),'note':'Upstream master branch; archive may change'},indent=2)); print(f'Extracted {len(names)} WAVs in {dest}')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('kind',choices=['demo','fsdd']); p.add_argument('--dest',type=Path); a=p.parse_args(); (demo if a.kind=='demo' else fsdd)(a.dest or ROOT/'data'/a.kind)
