import numpy as np
from src.preprocessing_reproducibility import preprocess_image, preprocess_split

def test_original_is_exact_copy():
    x=np.arange(28*28,dtype=np.uint8).reshape(28,28)
    y=preprocess_image(x,'original')
    assert np.array_equal(x,y) and y is not x

def test_methods_keep_shape_and_dtype():
    x=np.random.default_rng(1).integers(0,256,size=(4,28,28),dtype=np.uint8)
    for method in ('original','clahe','hist_eq'):
        y=preprocess_split(x,method)
        assert y.shape==x.shape and y.dtype==np.uint8
