import runpy
import numpy as np
f=runpy.run_path('work/run_study.py')
# The finite-sample correction must not return an empirical maximum at an
# unsupported nominal tail probability.
assert f['threshold'](np.arange(98),.01)==float('inf')
assert f['threshold'](np.arange(99),.01)==98
# Block aggregation counts one receiver-time event rather than every message.
d={'rx':np.array(['a','a','b','a']),'t':np.array([1.,2.,2.,11.])}
ids,idx,m=f['blocks'](d,np.array([0.,3.,2.,1.]),10)
assert len(ids)==3 and sorted(m.tolist())==[1.,2.,3.]
rate,n,events=f['fpr'](d,np.array([0.,3.,2.,1.]),2,10)
assert (n,events)==(3,1) and abs(rate-1/3)<1e-12
# A direct closing trajectory has a near-zero closest approach; parallel
# separated trajectories must not be marked as a warning at this threshold.
assert f['proxy'](np.array([0.,10.]),0,0,np.array([0.,0.]),5,0)
assert not f['proxy'](np.array([10.,10.]),5,0,np.array([0.,0.]),5,0)
print('PASS: calibration resolution, receiver-time aggregation, and warning geometry')
