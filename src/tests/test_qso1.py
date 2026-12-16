"""Regression tests for signed QSO1 data and distinct sink and aperture masses."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root / 'src'), str(root / 'plot')]
from run import _cumulative_central_events, WriteCentralEvents
from sms import WithNuclearSMS
from importlib import import_module

paper = import_module("plot_Kong+2027b")
SignedCurve = paper.SignedCurve
RotationComparison = paper.RotationComparison
Winners = paper.Winners

def test_masses():
    raw = [dict(t_cosmic_gyr=t,redshift=z,event_type='local_sink',
                delta_M_star_arrived_1pc=m) for t,z,m in [(1,6,8),(2,3,2)]]
    history = _cumulative_central_events(raw)
    assert [x['M_star_arrived_1pc'] for x in history] == [8,10]
    assert all('M_NSC' not in x for x in history)
    legacy = _cumulative_central_events([dict(t_cosmic_gyr=1,delta_M_NSC=8,M_NSC=8)])
    assert legacy[0]['M_star_arrived_1pc']==8 and 'M_NSC' not in legacy[0]
    samples = [dict(TimeGyr=t,MassMsun=m) for t,m in [(1,15),(2,13),(3,16)]]
    WithNuclearSMS(History=history, Records=[], BranchId=1, OrdinarySamples=samples)
    with TemporaryDirectory() as d:
        WriteCentralEvents(OutputDir=Path(d),Histories={0:history},SMSOptions={})
        e=pd.read_csv(Path(d)/'central_events.csv')
        np.testing.assert_equal(e.M_star_arrived_1pc.values,[8,10])
        np.testing.assert_equal(e.M_NSC.values,[15,13])

def test_signed():
    p=pd.read_csv(root/'data/Juodzbalis+2026Fig2/juodzbalis2026_fig2_points.csv')
    r=np.array([1.,160.])
    v=np.array([[1.,160.]])
    x,y=SignedCurve(radius=r,speed=v[0])
    assert np.isnan(x[2]) and np.isnan(y[2]) and x[0]==y[0]==-160
    profile=dict(r=r,v=v,h=np.array([1]),ref=v[0],deposited_stars=v,
                 nfw=v*0,sersic_stars=v*0,central_bh=v*0)
    with TemporaryDirectory() as d:
        RotationComparison(points=p,profile=profile,selected=1,output=Path(d))
        q=pd.read_csv(Path(d)/'signed_points.csv')
        assert len(q)==10 and q.fiducial.sum()==6
        np.testing.assert_allclose(q.model_km_s,q.r_pc)
        np.testing.assert_allclose(q.v_km_s,[-7.67,-7.52,10.98,4.21,-50,50,-20,-57,57,20])
        assert (q.filter(regex="_err_")>0).all().all()


def test_rotation_rankings():
    table = pd.DataFrame({
        "halo_id_z0": [17, 20, 3, 5, 21, 100],
        "M_UV": [-15, -16, -16.98, np.nan, -13, -16],
        "rotation_score": [31, 93, 0, 0, 93, np.nan],
        "max_rms": [50, 15, 0, 0, 15, 0],
    })
    assert Winners(table=table.iloc[::-1]) == {"rotation_score": 17, "max_rms": 20}
