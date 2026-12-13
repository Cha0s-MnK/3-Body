"""Reference substitutions for correctly classified Broad test encounters."""
import numpy as np
from audit_endpoints import Norm
from orbit_frame import Unit

Header = ('seed,split,n,pair,strict,position_angle_deg,position_ok,velocity_angle_deg,'
          'speed_abs,speed_only_ok,direction_only_ok,outer_velocity_ok,'
          'inner_angle_deg,phase_deg,phase_only_ok,inner_velocity_ok')


def Angle(a,b):
    return np.degrees(np.arccos(np.clip((Unit(a)*Unit(b)).sum(1),-1,1)))


def Report(seed,label,n,inner,outer,mu,u,up,r,rp,strict):
    x,v = u[:,:3],u[:,3:]
    y,w = r[:,:3],r[:,3:]
    xp,vp = up[:,:3],up[:,3:]
    yp,wp = rp[:,:3],rp[:,3:]
    h = np.cross(x,v)
    normal = Unit(h)
    # Fix the true osculating ellipse. Use only the predicted in-plane azimuth.
    projected = xp - (xp*normal).sum(1)[:,None]*normal
    assert np.min(Norm(projected))>1e-12 and np.min(Norm(wp))>1e-12
    # Kepler hodograph: v = mu / |h| * h_hat cross (e_vec + r_hat).
    def velocity(direction):
        e = np.cross(v,h)/mu[:,None]-Unit(x)
        return (mu/Norm(h))[:,None]*np.cross(normal,e+Unit(direction))
    np.testing.assert_allclose(velocity(x),v,atol=1e-10)
    speed = abs(Norm(wp)-Norm(w))
    direction = Norm(w)*Norm(Unit(wp)-Unit(w))
    np.testing.assert_allclose(Norm(wp-w)**2,
                               speed**2+Norm(wp)/Norm(w)*direction**2,atol=1e-12)
    def med(a):
        assert np.isfinite(a).all()
        return round(float(np.median(a)),6)
    print(seed,label,n,len(x),strict,med(Angle(y,yp)),(outer*Norm(yp-y)<=1).sum(),
          med(Angle(w,wp)),med(speed),(outer*speed<=.1).sum(),
          (outer*direction<=.1).sum(),(outer*Norm(wp-w)<=.1).sum(),
          med(Angle(x,xp)),med(Angle(x,projected)),
          (inner*Norm(velocity(projected)-v)<=.1).sum(),
          (inner*Norm(vp-v)<=.1).sum(),sep=',',flush=True)
