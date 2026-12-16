import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from lungcnn.data import FEATURES, TARGET, encode,prepare,synthetic,make_split,resample,scale,counts
from lungcnn.model import CNN,Conv1D,BatchNorm,Pool,Dropout,GAP,loss_and_grad,softmax
from lungcnn.train import fit,save_weights,load_weights
from lungcnn.evaluate import metrics,wilson,permutation_auc,paired_comparison
from lungcnn.run import run

class DataTests(unittest.TestCase):
    def setUp(self):
        self.f=synthetic()
    def test_semantic_mapping(self):
        f=encode(self.f)
        self.assertEqual(list(f.columns),list(FEATURES)+[TARGET])
        self.assertEqual(f[TARGET].tolist(),(self.f[TARGET]=="YES").astype(int).tolist())
        self.assertTrue((f["SMOKING"]==self.f["SMOKING"]-1).all())
    def test_invalid_input(self):
        for c,v in [("SMOKING",3),("AGE",float("inf")),("GENDER","?"),(TARGET,"1")]:
            f=self.f.copy()
            f[c]=v
            with self.assertRaises(ValueError):
                encode(f)
        with self.assertRaises(ValueError):
            encode(self.f.assign(EXTRA=1))
    def test_duplicate_and_conflict(self):
        x,y,a=prepare(pd.concat([self.f,self.f.iloc[:2]],ignore_index=True))
        self.assertGreaterEqual(a["duplicate_rows_removed"],2)
        f=self.f.iloc[:1].copy()
        f[TARGET]=f[TARGET].map({"YES":"NO","NO":"YES"})
        with self.assertRaises(ValueError):
            prepare(pd.concat([self.f,f],ignore_index=True))
    def test_disjoint_and_balanced(self):
        x,y,_=prepare(self.f)
        s=make_split(y)
        self.assertEqual(len(np.unique(np.concatenate([s.train,s.val,s.test]))),len(y))
        for a,b in [(s.train,s.val),(s.train,s.test),(s.val,s.test)]:
            self.assertFalse(np.intersect1d(a,b).size)
        ids=resample(y,s.train,2)
        self.assertEqual(counts(y[ids])["0"],counts(y[ids])["1"])
        self.assertTrue(np.isin(ids,s.train).all())
    def test_scaler_train_only(self):
        x,y,_=prepare(self.f);s=make_split(y)
        z,sc=scale(x,s)
        np.testing.assert_allclose(sc.mean_,x[s.train].mean(0),rtol=1e-6)
        x[s.test,0]+=1000
        _,sc2=scale(x,s)
        np.testing.assert_array_equal(sc.mean_,sc2.mean_)
        np.testing.assert_allclose(z[s.train].mean(0),0,atol=1e-5)

class ModelTests(unittest.TestCase):
    def test_full_shapes_and_parameter_count(self):
        model=CNN()
        trace=[]
        logits=model.forward(np.zeros((2,15,1)),trace=trace)
        self.assertEqual(logits.shape,(2,2))
        conv=[v[2] for v in trace if v[1]=="Conv1D"]
        self.assertEqual(conv,[[2,15,128],[2,15,128],[2,7,256],[2,7,256],[2,3,512],[2,3,256]])
        self.assertEqual([v[2][1] for v in trace if v[1]=="Pool"],[7,3])
        self.assertEqual(model.parameter_count(), 1241794)
    def test_conv_gradients(self):
        rng=np.random.default_rng(2)
        l=Conv1D(2,3,rng);x=rng.normal(size=(2,5,2)).astype(np.float32)
        out=l.forward(x,True);g=rng.normal(size=out.shape).astype(np.float32)
        dx=l.backward(g); dw=l.dw.copy()
        h=.002
        for arr,idx,expected in [(x,(0,1,0),dx[0,1,0]),(l.w,(1,2),dw[1,2])]:
            old=arr[idx];arr[idx]=old+h;plus=np.sum(l.forward(x,False)*g)
            arr[idx]=old-h;minus=np.sum(l.forward(x,False)*g);arr[idx]=old
            self.assertAlmostEqual(float((plus-minus)/(2*h)),float(expected),delta=.003)
    def test_bn_gradient(self):
        rng=np.random.default_rng(1);l=BatchNorm(3)
        x=rng.normal(size=(3,4,3)).astype(np.float32);g=rng.normal(size=x.shape).astype(np.float32)
        l.forward(x,True);dx=l.backward(g)
        i=(1,2,0);v=x[i];h=.002
        x[i]=v+h;a=np.sum(l.forward(x,True)*g)
        x[i]=v-h;b=np.sum(l.forward(x,True)*g);x[i]=v
        self.assertAlmostEqual(float((a-b)/(2*h)),float(dx[i]),delta=.003)
    def test_pool_gap(self):
        x=np.array([[[1],[4],[3],[2],[9]]],dtype=np.float32)
        p=Pool()
        np.testing.assert_array_equal(p.forward(x,True).ravel(),[4,3])
        np.testing.assert_array_equal(p.backward(np.ones((1,2,1))).ravel(),[0,1,1,0,0])
        g=GAP();self.assertAlmostEqual(float(g.forward(x,True)[0,0]),3.8,places=6)
        np.testing.assert_allclose(g.backward(np.ones((1,1))),.2)
    def test_dropout(self):
        x=np.ones((100,10),np.float32);d=Dropout(.2,np.random.default_rng(0))
        a=d.forward(x,True)
        self.assertTrue(np.isin(a,[0,1.25]).all())
        np.testing.assert_array_equal(d.forward(x,False),x)
    def test_stable_loss(self):
        logits=np.array([[1000.,1000.],[-1000.,1000.]])
        l,g=loss_and_grad(logits,np.array([0,1]))
        self.assertAlmostEqual(l,np.log(2)/2)
        np.testing.assert_allclose(g.sum(1),0)
        np.testing.assert_allclose(softmax(logits).sum(1),1)
    def test_fit_checkpoint(self):
        x,y,_=prepare(synthetic());s=make_split(y)
        x,_=scale(x,s);x=x[:,:,None]
        model,h,best=fit(x,y,resample(y,s.train,5),s.val,seed=5,epochs=2,width=8)
        self.assertTrue(1<=best<=len(h))
        p=model.predict(x[s.test]);self.assertTrue(np.isfinite(p).all())
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"w.npz";save_weights(model,path)
            np.testing.assert_array_equal(p,load_weights(path,8).predict(x[s.test]))
        with self.assertRaises(ValueError):
            fit(x,y,s.val,s.val,epochs=1,width=8)
    def test_full_network_gradient_step(self):
        rng=np.random.default_rng(10);x=rng.normal(size=(4,15,1)).astype(np.float32)
        m=CNN(4)
        from lungcnn.model import Adam
        before=m.snapshot();logits=m.forward(x,True)
        _,g=loss_and_grad(logits,np.array([0,1,0,1]));m.backward(g);Adam().step(m)
        self.assertFalse(np.array_equal(before["0.w"],m.snapshot()["0.w"]))
        self.assertTrue(np.isfinite(m.predict(x)).all())

class EvaluationTests(unittest.TestCase):
    def test_metrics(self):
        m=metrics(np.array([0,0,1,1]),np.array([.1,.2,.9,.3]),bootstrap=5)
        self.assertEqual((m["tn"],m["fp"],m["fn"],m["tp"]),(2,0,1,1))
        self.assertEqual(m["specificity"],1)
        self.assertEqual(m["recall_positive"],.5)
        self.assertEqual(m["auroc"],1)
        self.assertTrue(wilson(2,2)[0]<1)
    def test_paired_comparison(self):
        y=np.array([0,0,1,1])
        p=np.array([.1,.2,.8,.9])
        v=paired_comparison(y,p,p,bootstrap=5)
        self.assertEqual(v["mcnemar_exact_two_sided_p"],1.)
        self.assertEqual(v["paired_stratified_bootstrap95"],[0.,0.])
    def test_invalid_metrics(self):
        with self.assertRaises(ValueError):
            metrics([0,1],[.5,1.2])
        with self.assertRaises(ValueError):
            metrics([1,1],[.2,.4])
    def test_permutation(self):
        rng=np.random.default_rng(1)
        x=rng.normal(size=(12,15,1)).astype(np.float32)
        scores=permutation_auc(CNN(width=8),x,np.arange(12)%2,2)
        self.assertEqual(len(scores),15)
        self.assertTrue(np.isfinite(scores).all())

class IntegrationTests(unittest.TestCase):
    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"demo"
            run(["--synthetic","--compact-smoke","--epochs","1","--seeds","42",
                 "--bootstrap","5","--permutations","2","--output",str(out)])
            self.assertTrue(json.loads((out/"complete.json").read_text())["completed"])
            manifest=json.loads((out/"manifest.json").read_text())
            self.assertIn("SYNTHETIC",manifest["status"])
            self.assertTrue((out/"seed_42"/"cnn_weights.npz").exists())
            self.assertTrue((out/"seed_42"/"importance.png").exists())
            self.assertTrue((out/"seed_42"/"baseline_metrics.json").exists())
            self.assertTrue((out/"development_embeddings.png").exists())
            self.assertTrue((out/"seed_42"/"paired_comparisons.json").exists())
            with self.assertRaises(FileExistsError):
                run(["--synthetic","--output",str(out)])

if __name__=="__main__":
    unittest.main()
