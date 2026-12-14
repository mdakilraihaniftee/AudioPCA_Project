import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from audio_pca import *
import pytest

@pytest.mark.parametrize('n',[1,123,400,401,1234,8000])
def test_frame_roundtrip(n):
    x=np.random.default_rng(n).normal(size=n)
    np.testing.assert_allclose(unframe(frame_audio(x),n),x,atol=1e-12)

@pytest.mark.parametrize('n',[1,123,400,401,1234,8000])
def test_stft_roundtrip(n):
    x=np.random.default_rng(n).normal(size=n)
    np.testing.assert_allclose(invert_stft(stft_features(x),n),x,atol=1e-12)

def test_pca_equations():
    X=np.random.default_rng(3).normal(size=(12,80)); p=PCA.fit(X); e=PCA.fit(X,'eigh')
    np.testing.assert_allclose(p.variance,e.variance,atol=1e-10)
    np.testing.assert_allclose(p.basis.T@p.basis,np.eye(12),atol=1e-10)
    np.testing.assert_allclose(p.reconstruct(X,12),X,atol=1e-10)
    np.testing.assert_allclose(p.reconstruct(X,0),np.repeat(p.mean,X.shape[1],axis=1))
    assert np.all(np.diff(p.cumulative)>=0)
    assert abs(p.cumulative[-1]-1)<1e-12

def test_pca_rank_error():
    X=np.random.default_rng(9).normal(size=(10,40)); p=PCA.fit(X)
    for k in (0,1,4,9):
        err=np.linalg.norm(X-p.reconstruct(X,k))**2
        np.testing.assert_allclose(err,39*p.variance[k:].sum(),rtol=1e-10)

@pytest.mark.parametrize('method',['Indicator regression','LDA','1-NN'])
def test_classifiers(method):
    rng=np.random.default_rng(7); X=np.hstack([rng.normal(-3,.2,(2,20)),rng.normal(3,.2,(2,20))]); y=np.repeat([0,1],20)
    np.testing.assert_array_equal(fit_predict(method,X,y,np.array([[-3,3],[-3,3]])),[0,1])

def test_splits():
    clips=[Clip(f'{d}_{s}_0',d,s,np.ones(400)) for d in range(10) for s in 'abcdef']
    parts,groups=split_speakers(clips,42); assert [len(parts[k]) for k in ['train','validation','test']]==[40,10,10]
    assert not (set(groups['train'])&set(groups['test']) or set(groups['train'])&set(groups['validation']) or set(groups['validation'])&set(groups['test']))

def test_features():
    assert spectral_descriptor(np.sin(np.arange(2000)/10)).shape==(384,)

def test_aggregate():
    a=np.array([1.,2.,3.]); b=np.zeros(3); q=aggregate([scores(a,b)]); assert q['relative_error']==1 and q['snr_db']==0
