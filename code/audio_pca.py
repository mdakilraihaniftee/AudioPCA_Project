"""Quantitative Foundations: audio PCA, reconstruction and digit classification.
Samples are columns throughout, matching lecture C1-C4.
"""
from __future__ import annotations
import argparse, csv, json, math, re
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from scipy import signal
from scipy.io import wavfile
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SR, FRAME, HOP = 8000, 400, 200
DESCRIPTOR_SHAPE = (24, 16)
EPS = 1e-12
LDA_RIDGE = 1e-3

@dataclass
class PCA:
    mean: np.ndarray
    basis: np.ndarray
    variance: np.ndarray
    @classmethod
    def fit(cls, X, method='svd'):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] < 2: raise ValueError('PCA needs at least two column samples')
        mu = X.mean(axis=1, keepdims=True)
        C = X-mu
        if method == 'svd':
            U,s,_ = np.linalg.svd(C, full_matrices=False)
            v = s**2/(X.shape[1]-1)
        elif method == 'eigh':
            v,U = np.linalg.eigh(C@C.T/(X.shape[1]-1)); v=v[::-1].clip(0); U=U[:,::-1]
        else: raise ValueError(method)
        return cls(mu,U,v)
    @property
    def cumulative(self): return np.cumsum(self.variance)/max(self.variance.sum(),EPS)
    def k_for(self, fraction): return int(min(len(self.variance), np.searchsorted(self.cumulative,fraction)+1))
    def encode(self,X,k): return self.basis[:,:k].T@(X-self.mean)
    def decode(self,Z): return self.basis[:,:Z.shape[0]]@Z+self.mean
    def reconstruct(self,X,k): return self.decode(self.encode(X,k))

@dataclass
class Clip:
    name: str
    digit: int
    speaker: str
    audio: np.ndarray

def read_audio(path):
    sr,a = wavfile.read(path)
    if a.dtype.kind in 'iu':
        info=np.iinfo(a.dtype)
        a=(a.astype(float)-128)/128 if a.dtype==np.uint8 else a.astype(float)/max(abs(info.min),info.max)
    else: a=a.astype(float)
    if a.ndim==2: a=a.mean(axis=1)
    if sr != SR:
        g=math.gcd(sr,SR); a=signal.resample_poly(a,SR//g,sr//g)
    if not len(a) or not np.isfinite(a).all() or np.linalg.norm(a)<EPS: raise ValueError(f'Empty, nonfinite or silent audio: {path}')
    return a

def load_dataset(folder):
    clips=[]
    for path in sorted(Path(folder).rglob('*.wav')):
        m=re.fullmatch(r'([0-9])_(.+)_(\d+)',path.stem)
        if m: clips.append(Clip(path.stem,int(m[1]),m[2],read_audio(path)))
    if not clips: raise ValueError('No digit_speaker_index.wav files found. See README.')
    if len({c.name for c in clips})!=len(clips): raise ValueError('Duplicate clip identifiers')
    return clips

def split_speakers(clips, seed):
    speakers=sorted({c.speaker for c in clips})
    if len(speakers)<3: raise ValueError('At least 3 speakers required for disjoint train/validation/test')
    speakers=list(np.random.default_rng(seed).permutation(speakers))
    nv=max(1,len(speakers)//6); nt=max(1,len(speakers)//6)
    groups={'train':speakers[nv+nt:], 'validation':speakers[:nv], 'test':speakers[nv:nv+nt]}
    out={key:[c for c in clips if c.speaker in sp] for key,sp in groups.items()}
    if any(set(c.digit for c in v)!=set(range(10)) for v in out.values()): raise ValueError('Each split must contain digits 0-9')
    return out,groups

def frame_audio(a):
    count=max(1,1+math.ceil((len(a)-FRAME)/HOP))
    padded=np.pad(a,(0,(count-1)*HOP+FRAME-len(a)))
    return np.lib.stride_tricks.sliding_window_view(padded,FRAME)[::HOP].T.copy()

def unframe(X,n):
    out=np.zeros((X.shape[1]-1)*HOP+FRAME); weights=np.zeros_like(out)
    for i,frame in enumerate(X.T):
        sl=slice(i*HOP,i*HOP+FRAME); out[sl]+=frame; weights[sl]+=1
    return (out/np.maximum(weights,1))[:n]

def stft_features(a):
    # One-sided complex STFT: keeping both real and imaginary parts allows direct inversion.
    _,_,S=signal.stft(a if len(a)>=FRAME else np.pad(a,(0,FRAME-len(a))),fs=SR,nperseg=FRAME,noverlap=FRAME-HOP,window='hann',boundary='zeros',padded=True)
    return np.vstack([S.real,S.imag])

def invert_stft(X,n):
    d=X.shape[0]//2; S=X[:d]+1j*X[d:]
    _,a=signal.istft(S,fs=SR,nperseg=FRAME,noverlap=FRAME-HOP,window='hann',input_onesided=True,boundary=True)
    return a[:n]

RECONSTRUCTION_METHODS = {
    'waveform': (frame_audio, unframe),
    'stft': (stft_features, invert_stft),
}

def scores(a,b):
    err=a-b; e=float(err@err); p=float(a@a)
    return e,p,len(a)

def aggregate(items):
    e,p,n=np.array(items).sum(axis=0)
    return {'mse':float(e/n),'rmse':float(np.sqrt(e/n)), 'relative_error':float(np.sqrt(e/max(p,EPS))), 'snr_db':float(10*np.log10(max(p,EPS)/max(e,EPS)))}

def spectral_descriptor(a):
    """Fixed 16 time bins x 24 frequency bands, log power; no fitted preprocessing."""
    # Trim near-silence for classification only (not for reconstruction).
    active=np.flatnonzero(np.abs(a)>max(np.max(np.abs(a))*.035,EPS))
    if len(active): a=a[active[0]:active[-1]+1]
    S=stft_features(a); d=S.shape[0]//2
    power=S[:d]**2+S[d:]**2
    # Peak normalization removes recording gain. Frequency bands are linear, not mel.
    power/=max(power.max(),EPS)
    frequency_bands, time_bins = DESCRIPTOR_SHAPE
    bands=np.array([power[idx].mean(axis=0) for idx in np.array_split(np.arange(d),frequency_bands)])
    log=np.log1p(1000*bands)
    old=np.linspace(0,1,log.shape[1]); new=np.linspace(0,1,time_bins)
    return np.array([np.interp(new,old,row) for row in log]).ravel()

def affine(Z): return np.vstack([np.ones(Z.shape[1]),Z])

def fit_predict(method,train,y,test,ridge=LDA_RIDGE):
    classes=np.unique(y)
    if method=='Indicator regression':
        Y=(classes[:,None]==y[None,:]).astype(float)
        # Stable least squares equivalent to W=YZ^T(ZZ^T)^-1 when full rank.
        W=np.linalg.lstsq(affine(train).T,Y.T,rcond=None)[0].T
        return classes[np.argmax(W@affine(test),axis=0)]
    if method=='LDA':
        mu=np.column_stack([train[:,y==k].mean(axis=1) for k in classes])
        res=np.concatenate([train[:,y==k]-mu[:,i:i+1] for i,k in enumerate(classes)],axis=1)
        cov=res@res.T/(len(y)-len(classes)); scale=max(np.trace(cov)/len(cov),EPS)
        # Explicit numerical regularization of lecture pooled covariance.
        A=np.linalg.solve(cov+ridge*scale*np.eye(len(cov)),mu)
        prior=np.array([(y==k).mean() for k in classes])
        delta=A.T@test-.5*np.sum(mu*A,axis=0)[:,None]+np.log(prior)[:,None]
        return classes[delta.argmax(axis=0)]
    if method=='1-NN': return y[cdist(test.T,train.T,'sqeuclidean').argmin(axis=1)]
    raise ValueError(method)

def save_plot(path):
    plt.tight_layout(); plt.savefig(path,dpi=150,bbox_inches='tight'); plt.close()

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

def sample_training_frames(transform, train_clips, seed, max_frames):
    train = np.concatenate([transform(clip.audio) for clip in train_clips], axis=1)
    all_frames = train.shape[1]
    if all_frames > max_frames:
        indices = np.random.default_rng(seed).choice(all_frames, max_frames, replace=False)
        train = train[:, indices]
    return train, all_frames

def fit_frame_pca(method, train_clips, out, seed, max_frames):
    transform, _ = RECONSTRUCTION_METHODS[method]
    train, all_frames = sample_training_frames(transform, train_clips, seed, max_frames)
    model = PCA.fit(train)
    del train

    dimension, component_count = model.basis.shape
    k90 = model.k_for(.9)
    summary = {
        'dimension': dimension,
        'training_frames_total': all_frames,
        'training_frames_used': min(all_frames, max_frames),
        'k90': k90,
        'k95': model.k_for(.95),
        'first10_variance': float(model.cumulative[min(9, component_count - 1)]),
    }
    np.savez_compressed(out / f'{method}_pca.npz', mean=model.mean, basis=model.basis, variance=model.variance)
    print(f"{method}: PCA fitted on {summary['training_frames_used']} training frames; k90={k90}", flush=True)

    components = np.arange(1, component_count + 1)
    _, (scree, cumulative) = plt.subplots(1, 2, figsize=(9, 3.4))
    scree.semilogy(components, np.maximum(model.variance, EPS))
    scree.set(xlabel='Component', ylabel='Variance (log scale)', title='Scree plot')
    cumulative.plot(components, 100 * model.cumulative)
    cumulative.axhline(90, ls='--')
    cumulative.axvline(k90, ls=':')
    cumulative.set(xlabel='Components', ylabel='Cumulative variance (%)', title=f'90% variance: k={k90}', ylim=(0, 102))
    save_plot(out / f'{method}_variance.png')

    fig, axes = plt.subplots(3, 2, figsize=(9, 6), sharex=True)
    axes[0, 0].plot(model.mean[:, 0])
    axes[0, 0].set_title('Mean frame')
    axes[0, 0].grid(alpha=.2)
    total_variance = max(model.variance.sum(), EPS)
    for i, axis in enumerate(axes.flat[1:]):
        if i >= component_count:
            axis.set_visible(False)
            continue
        axis.plot(model.basis[:, i])
        axis.set_title(f'PC {i + 1} ({100 * model.variance[i] / total_variance:.1f}%)')
        axis.grid(alpha=.2)
    fig.supxlabel('Sample within frame' if method == 'waveform' else 'Real bins followed by imaginary bins')
    save_plot(out / f'{method}_components.png')
    return model, summary

def analyze_reconstruction(method,split,out,seed,max_frames):
    transform, invert = RECONSTRUCTION_METHODS[method]
    model, summary = fit_frame_pca(method, split['train'], out, seed, max_frames)
    d, maxk = model.basis.shape
    k90 = summary['k90']
    ks=sorted({0,1,5,10,20,50,100,150,200,250,300,350,k90,summary['k95'],model.k_for(.99),maxk}&set(range(maxk+1)))
    rows=[]; per_clip=[]; samples=[next(c for c in split['test'] if c.digit==digit) for digit in [0,3,7]]; chosen={c.name for c in samples}; rendered={}
    for subset in ('validation','test'):
        totals={k:[] for k in ks}; nframes=0; nraw=0
        for c in split[subset]:
            X=transform(c.audio); nframes+=X.shape[1]; nraw+=len(c.audio)
            Z=model.encode(X,maxk)
            for k in ks:
                rec=invert(model.decode(Z[:k]),len(c.audio)); s=scores(c.audio,rec); totals[k].append(s)
                if subset=='test':
                    per_clip.append({'clip':c.name,'digit':c.digit,'k':k,**aggregate([s])})
                    if c.name in chosen: rendered.setdefault(c.name,{})[k]=rec
        for k in ks:
            rows.append({'split':subset,'k':k,'explained_variance':float(model.cumulative[k-1]) if k else 0., 'feature_reduction':1-k/d,**aggregate(totals[k]),'coefficient_ratio':nraw/(k*nframes) if k else None,'ratio_with_shared_basis':nraw/(k*nframes+d*(k+1))})
    write_csv(out/f'{method}_reconstruction.csv',rows); write_csv(out/f'{method}_per_clip.csv',per_clip)
    test=[r for r in rows if r['split']=='test']; val=[r for r in rows if r['split']=='validation']; target=next((r['k'] for r in val if r['relative_error']<=.10),None)
    fig,ax=plt.subplots(1,2,figsize=(9,3.5));
    for subset,style in [('validation','--'),('test','-')]:
        rs=[r for r in rows if r['split']==subset]; ax[0].plot(ks,[100*r['relative_error'] for r in rs],style,marker='o',label=subset); ax[1].plot(ks,[r['snr_db'] for r in rs],style,marker='o',label=subset)
    ax[0].set(ylabel='Relative L2 error (%)',xlabel='Components'); ax[1].set(ylabel='SNR (dB; numerical floor)',xlabel='Components'); ax[0].legend(); ax[1].legend(); save_plot(out/f'{method}_quality.png')
    audio_dir=out/'audio'/method; audio_dir.mkdir(parents=True,exist_ok=True)
    export_k=sorted(({1,5,20,50,100,k90,maxk} | ({target} if target is not None else set()))&set(ks)); demos=[]
    for c in samples:
        # Shared gain avoids clipping without making each reconstruction sound equally loud.
        gain=max(1.,np.max(np.abs(c.audio)),max(np.max(np.abs(rendered[c.name][k])) for k in export_k))
        def save_wav(name,a):
            wavfile.write(audio_dir/name,SR,np.round(np.clip(a/gain,-1,1)*32767).astype(np.int16))
        orig=f'{c.name}_original.wav'; save_wav(orig,c.audio); versions=[]
        for k in export_k:
            fname=f'{c.name}_k{k:03d}.wav'; save_wav(fname,rendered[c.name][k]); versions.append({'k':k,'file':fname})
        demos.append({'name':c.name,'original':orig,'versions':versions,'shared_gain':float(gain)})
    c=samples[0]; pick=sorted({1,20,k90,maxk}&set(ks)); series=[('Original',c.audio)]+[(f'k={k}',rendered[c.name][k]) for k in pick]
    fig,ax=plt.subplots(len(series),2,figsize=(10,2*len(series)),squeeze=False)
    peak=max(np.max(np.abs(a)) for _,a in series); ref=max(np.max(np.abs(stft_features(c.audio))),EPS)
    for i,(title,a) in enumerate(series):
        ax[i,0].plot(np.arange(len(a))/SR,a,lw=.6); ax[i,0].set(ylim=(-peak*1.05,peak*1.05),ylabel=title,xlabel='Seconds')
        S=stft_features(a); q=S.shape[0]//2; db=20*np.log10(np.maximum(np.sqrt(S[:q]**2+S[q:]**2)/ref,1e-5))
        ax[i,1].imshow(db,origin='lower',aspect='auto',extent=[0,(S.shape[1]-1)*HOP/SR,0,SR/2],vmin=-65,vmax=3,cmap='magma'); ax[i,1].set(xlabel='Seconds',ylabel='Hz')
    save_plot(out/f'{method}_examples.png')
    return {**summary, 'validation_k_for_10pct_error': target, 'rows': rows, 'demos': demos}

def classification_data(split):
    features = {name: np.column_stack([spectral_descriptor(clip.audio) for clip in clips])
                for name, clips in split.items()}
    labels = {name: np.array([clip.digit for clip in clips]) for name, clips in split.items()}
    return features, labels

def classify(split,out):
    X, y = classification_data(split)
    pca=PCA.fit(X['train']); kmax=min(pca.basis.shape[1],len(y['train'])-10); ks=sorted(set(k for k in [2,5,10,20,30,50,75,100,pca.k_for(.9)] if k<=kmax))
    if not ks: raise ValueError('Not enough training examples for classification')
    Z={s:pca.encode(a,max(ks)) for s,a in X.items()}; methods=['Indicator regression','LDA','1-NN']; rows=[]; summary=[]; matrices=[]; pred_rows=[]
    for method in methods:
        accs=[]
        for k in ks:
            pred=fit_predict(method,Z['train'][:k],y['train'],Z['validation'][:k]); acc=float(np.mean(pred==y['validation'])); accs.append(acc); rows.append({'method':method,'k':k,'validation_accuracy':acc})
        # Smaller k wins ties; validation only.
        k=ks[int(np.argmax(accs))]; pred=fit_predict(method,Z['train'][:k],y['train'],Z['test'][:k]); summary.append({'method':method,'k':k,'validation_accuracy':max(accs),'test_accuracy':float(np.mean(pred==y['test'])),'correct':int(np.sum(pred==y['test'])),'total':len(pred)})
        cm=np.zeros((10,10),dtype=int); np.add.at(cm,(y['test'],pred),1); matrices.append(cm)
        for c,p in zip(split['test'],pred): pred_rows.append({'clip':c.name,'method':method,'k':k,'true':c.digit,'predicted':int(p)})
    pred=fit_predict('1-NN',X['train'],y['train'],X['test']); vp=fit_predict('1-NN',X['train'],y['train'],X['validation']); summary.append({'method':'Raw descriptor 1-NN','k':X['train'].shape[0],'validation_accuracy':float(np.mean(vp==y['validation'])),'test_accuracy':float(np.mean(pred==y['test'])),'correct':int(np.sum(pred==y['test'])),'total':len(pred)})
    cm=np.zeros((10,10),dtype=int); np.add.at(cm,(y['test'],pred),1); matrices.append(cm)
    for c,p in zip(split['test'],pred): pred_rows.append({'clip':c.name,'method':'Raw descriptor 1-NN','k':X['train'].shape[0],'true':c.digit,'predicted':int(p)})
    write_csv(out/'classification_validation.csv',rows); write_csv(out/'classification_summary.csv',summary); write_csv(out/'classification_predictions.csv',pred_rows)
    np.savez_compressed(out/'classification_pca.npz',mean=pca.mean,basis=pca.basis,variance=pca.variance)
    fig,ax=plt.subplots(1,2,figsize=(10,3.7));
    for method in methods:
        rs=[r for r in rows if r['method']==method]; ax[0].plot(ks,[100*r['validation_accuracy'] for r in rs],marker='o',label=method)
    ax[0].set(xlabel='PCA components',ylabel='Validation accuracy (%)',ylim=(0,105)); ax[0].legend(fontsize=8)
    ax[1].barh([r['method'] for r in summary],[100*r['test_accuracy'] for r in summary]); ax[1].set(xlabel='Held-out speaker accuracy (%)',xlim=(0,105)); save_plot(out/'classification_accuracy.png')
    fig,ax=plt.subplots(2,2,figsize=(8,7)); vmax=max(m.max() for m in matrices)
    for a,cm,r in zip(ax.flat,matrices,summary):
        a.imshow(cm,cmap='Blues',vmin=0,vmax=vmax); a.set(title=f"{r['method']} ({100*r['test_accuracy']:.1f}%)",xlabel='Predicted digit',ylabel='True digit',xticks=range(10),yticks=range(10))
        for i,j in np.ndindex(cm.shape):
            if cm[i,j]: a.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=7,color='white' if cm[i,j]>vmax/2 else 'black')
    save_plot(out/'classification_confusion.png')
    plt.figure(figsize=(5,4)); xy=pca.encode(X['test'],2)
    for d in range(10): plt.scatter(xy[0,y['test']==d],xy[1,y['test']==d],label=str(d),s=15)
    plt.xlabel('PC1'); plt.ylabel('PC2'); plt.legend(ncol=2,fontsize=8); plt.title('Held-out speaker: PCA feature space'); save_plot(out/'classification_embedding.png')
    return {'descriptor_dim':X['train'].shape[0],'candidate_k':ks,'summary':summary,'confusion_matrices':[m.tolist() for m in matrices],'lda_ridge':LDA_RIDGE}

def experiment_parser(description, output_name, *, frame_pca=True):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--data', type=Path, default=ROOT / 'data' / 'demo', help='Directory of digit_speaker_index.wav recordings')
    parser.add_argument('--out', type=Path, default=ROOT / 'results' / output_name, help='Output directory')
    parser.add_argument('--dataset-label', help='Human-readable provenance for custom data')
    parser.add_argument('--seed', type=int, default=42, help='Speaker split seed (default: 42)')
    if frame_pca:
        parser.add_argument('--max-frames', type=frame_limit, default=20000, help='Maximum training frames per PCA (default: 20000)')
    return parser

def frame_limit(value):
    limit = int(value)
    if limit < 400:
        raise argparse.ArgumentTypeError('--max-frames must be at least 400')
    return limit

def prepare_experiment(args):
    label = args.dataset_label
    if not label:
        label = ('SYNTHETIC eSpeak demo (not FSDD)' if args.data.resolve() == (ROOT / 'data' / 'demo').resolve()
                 else 'User-provided audio; provenance not independently verified')
    clips = load_dataset(args.data)
    split, groups = split_speakers(clips, args.seed)
    counts = {name: len(subset) for name, subset in split.items()}
    print(label, counts, groups, flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = [
        {'clip': clip.name, 'digit': clip.digit, 'speaker': clip.speaker, 'split': name, 'samples': len(clip.audio)}
        for name, subset in split.items()
        for clip in subset
    ]
    write_csv(args.out / 'split_manifest.csv', manifest)
    metadata = {
        'dataset': label, 'seed': args.seed, 'sample_rate': SR, 'frame': FRAME, 'hop': HOP,
        'n_clips': len(clips), 'speakers': groups, 'split_counts': counts,
    }
    return split, metadata

def run_experiments(args, methods=(), *, classification=False, report=False):
    split, metrics = prepare_experiment(args)
    metrics['reconstruction'] = {
        method: analyze_reconstruction(method, split, args.out, args.seed, args.max_frames)
        for method in methods
    }
    if classification:
        metrics['classification'] = classify(split, args.out)
    (args.out / 'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False))

    if report:
        from make_report import make_report
        make_report(args.out)
    print(f'Finished. Results: {args.out}', flush=True)

def main():
    parser = experiment_parser(__doc__, 'demo')
    parser.add_argument('--waveform-only', action='store_true')
    parser.add_argument('--skip-classification', action='store_true')
    args = parser.parse_args()
    methods = ('waveform',) if args.waveform_only else RECONSTRUCTION_METHODS
    run_experiments(args, methods, classification=not args.skip_classification, report=True)

if __name__=='__main__': main()
