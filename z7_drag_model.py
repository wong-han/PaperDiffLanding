"""State-dependent drag shared by V3 NumPy linearization and Torch rollout.

Matches Rocket6DoFDiff: no altitude clipping, fixed cv=0.5, and an altitude-gated
lateral wind. Jacobians apply away from the wind gate's discontinuous boundaries.
"""
import numpy as np
import torch

def drag_environment(env):
    if env is None:
        return None
    values={k:float(env.get(k,v)) for k,v in {
        'k_drag':0.,'H_scale':8.4,'wind_y':0.,
        'gust_alt_min':.5,'gust_alt_max':1.,
    }.items()}
    if not all(np.isfinite(v) for v in values.values()):
        raise ValueError('drag environment must be finite')
    if values['H_scale']<=0 or values['k_drag']<0:
        raise ValueError('H_scale must be positive and k_drag nonnegative')
    if values['gust_alt_min']>=values['gust_alt_max']:
        raise ValueError('gust altitude bounds must be increasing')
    return values

def drag_numpy(x,env):
    """Return force (3,) and d(force)/d(x) (3,7), including h/v dependence."""
    v=np.asarray(x[4:7],dtype=float).copy()
    if env['gust_alt_min']<x[1]<env['gust_alt_max']:
        v[1]-=env['wind_y']
    speed=np.sqrt(v@v+1e-12)
    q=env['k_drag']*np.exp(-x[1]/env['H_scale'])
    a=speed+.5*speed**2
    force=-q*a*v
    jac=np.zeros((3,7))
    jac[:,1]=-force/env['H_scale']
    jac[:,4:7]=-q*(a*np.eye(3)+(1.+speed)/speed*np.outer(v,v))
    return force,jac

def drag_torch(x,env):
    """Force with exactly the same altitude, speed and wind law as the simulator."""
    inside=((x[1]>env['gust_alt_min'])&(x[1]<env['gust_alt_max'])).to(x.dtype)
    wind=torch.stack((torch.zeros_like(x[1]),inside*env['wind_y'],torch.zeros_like(x[1])))
    v=x[4:7]-wind
    speed=torch.sqrt(torch.sum(v*v)+1e-12)
    q=env['k_drag']*torch.exp(-x[1]/env['H_scale'])
    return -q*(1.+.5*speed)*speed*v
