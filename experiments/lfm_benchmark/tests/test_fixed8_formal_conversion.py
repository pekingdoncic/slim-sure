import numpy as np
from eval_pipelines import fixed8_hloc_inputs as stream
from eval_pipelines.hloc_bridge import convert,pixels

def test_streamed_indices_match_reference_across_pairs_and_score_ties():
    pairs=[]
    for n,m,c in [
        ("a","b",[[0,0,1,1,.8],[.3,.1,3.6,2,.8],[3.9,2,3.6,2,.7],[7.6,5,7,7,.6]]),
        ("b","c",[[12,10,.5,.5,.9],[.5,1.5,9,8,.7]]),
        ("a","c",[])]:
        x=np.array(c,dtype=np.float32).reshape(-1,5)
        pairs.append((n,m,dict(mkpts0=x[:,:2],mkpts1=x[:,2:4],mconf=x[:,4],native_idx=np.arange(len(x),dtype=np.int32))))
    features,matches,_=convert(pairs);wh=[21,17]
    for source,target,x in pairs:
        a,b=[stream.pack(x[k],wh) for k in ("mkpts0","mkpts1")]
        u,v=[stream.pack(features[k],wh) for k in (source,target)]
        assert np.array_equal(stream.unpack(u,wh),features[source])
        actual=stream.assign(np.searchsorted(u,a),np.searchsorted(v,b),x["mconf"],x["native_idx"],len(u))
        assert np.array_equal(actual[0],matches[source,target][0])
        assert np.array_equal(actual[1],matches[source,target][1])

def test_boundary_for_inloc_and_consumer_index_size():
    xy=np.array([[-.49,.5],[65536.2,3998.5],[8.2,1.9]],dtype=np.float32)
    assert np.array_equal(pixels(xy),stream.unpack(stream.pack(xy,[70000,4000]),[70000,4000]))
    ids,score,n=stream.assign(np.array([33767,33767]),np.array([66000,66002]),np.array([.9,.7]),np.array([0,1]),33768,np.array([False,True]))
    assert ids.dtype==np.int32 and ids[33767]==66002 and n==1
