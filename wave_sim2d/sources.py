"""Sparse additive sources for the calibrated nine-point recurrence; no Qt.

Gaussian incident fields are superpositions of retarded propagating plane waves.
Only immutable strip data is prepared, never a full-grid/time incident stack.
"""
from dataclasses import dataclass
import math
import numpy as np
import torch
from .config import ConfigurationError, SourceTime, KERNEL_SCALE

SOURCE_BUFFER_LIMIT = 128*1024**2
GAUSSIAN_COMPONENTS = 64
GAUSSIAN_SPECTRAL_CUTOFF = 3.0  # q = k_transverse*w0/2; omitted waist weight erfc(3)


@dataclass(frozen=True)
class PreparedSource:
    indices: np.ndarray
    weights: np.ndarray
    omega: float
    amplitude: float
    phase: float
    time: SourceTime = SourceTime()
    profile: str = 'point'

    def status(self, t):
        return self.time.status(t)

    @property
    def buffer_bytes(self):
        return 4*(self.indices.nbytes+self.weights.nbytes)


@dataclass(frozen=True)
class PreparedBeam:
    indices: np.ndarray
    weights: np.ndarray
    incident_indices: np.ndarray
    delays: np.ndarray
    angular_weights: np.ndarray
    phasors: np.ndarray
    omega: float
    amplitude: float
    phase: float
    time: SourceTime
    profile: str
    first_delay: float
    last_delay: float
    buffer_bytes: int

    def status(self, t):
        return self.time.status(t, self.first_delay, self.last_delay)


def angular_components(source):
    """Carrier angular spectrum, unnormalized truncated Gaussian quadrature.

    Every component is a causal plane-wave waveform with the same temporal
    definition. At the carrier the waist spectrum is exp(-(k_s*w0/2)^2).
    Its propagating integral is approximated on |k_s*w0/2|<=3; w0/lambda>=2.
    """
    if source.profile == 'uniform':
        return np.array([1.]), np.array([0.]), np.array([1.])
    q, weight = np.polynomial.legendre.leggauss(GAUSSIAN_COMPONENTS)
    q = q*GAUSSIAN_SPECTRAL_CUTOFF
    sine = 2*q/(source.waist_radius*source.omega)
    cosine = np.sqrt(1-sine*sine)
    weight = weight*GAUSSIAN_SPECTRAL_CUTOFF*np.exp(-q*q)/math.sqrt(math.pi)
    return cosine, sine, weight


def prepare_beam(grid, source, n, gamma, border, walls, buffer_limit):
    c, s = math.cos(source.angle), math.sin(source.angle)
    c=0. if abs(c)<1e-14 else c
    s=0. if abs(s)<1e-14 else s
    extent = source.aperture/2 if source.profile == 'uniform' else 4*source.waist_radius
    endpoints = [(source.start[0]-s*v, source.start[1]+c*v) for v in (-extent, extent)]
    if any(not 2*grid.dx <= x <= grid.width-2*grid.dx or
           not 2*grid.dx <= y <= grid.height-2*grid.dx for x, y in endpoints):
        raise ConfigurationError('The complete beam aperture and stencil support must fit inside the domain.')
    # Only a padded finite segment, in 64-row tiles; never a full-grid source plane.
    x0=max(1,math.floor(min(x for x,y in endpoints)/grid.dx)-2)
    x1=min(grid.nx-1,math.ceil(max(x for x,y in endpoints)/grid.dx)+2)
    y0=max(1,math.floor(min(y for x,y in endpoints)/grid.dx)-2)
    y1=min(grid.ny-1,math.ceil(max(y for x,y in endpoints)/grid.dx)+2)
    row_bytes=max(1,x1-x0)*256
    if row_bytes>buffer_limit:
        raise ConfigurationError('Beam raster workspace exceeds the source buffer budget.')
    columns=(np.arange(x0,x1)+.5)*grid.dx-source.start[0]
    targets, neighbours, coefficients = [], [], []
    count = 0
    tile_height=min(64,max(1,buffer_limit//(2*row_bytes)))
    for lo in range(y0,y1,tile_height):
        hi=min(y1,lo+tile_height)
        if count*128+(hi-lo)*row_bytes>buffer_limit:
            raise ConfigurationError('Beam raster and sparse support exceed the source buffer budget.')
        rows=((np.arange(lo,hi)+.5)*grid.dx-source.start[1])[:,None]
        r=c*columns+s*rows; tangent=-s*columns+c*rows
        iy,ix=np.broadcast_arrays(np.arange(lo,hi)[:,None],np.arange(x0,x1)[None,:])
        for oy,ox in ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)):
            nr=r+(c*ox+s*oy)*grid.dx
            jump=(r>=0).astype(np.int8)-(nr>=0).astype(np.int8)
            midpoint=tangent+(-s*ox+c*oy)*grid.dx/2
            keep=(jump!=0)&(np.abs(midpoint)<extent)
            ii=iy[keep]*grid.nx+ix[keep]
            count+=len(ii)
            # Early sparse-list admission, before concatenation/spectral expansion.
            if count*128>buffer_limit:
                raise ConfigurationError('Beam sparse support exceeds the source buffer budget.')
            targets.append(ii);neighbours.append(ii+oy*grid.nx+ox)
            coefficients.append(jump[keep]*(.066 if ox and oy else .184)/(KERNEL_SCALE*grid.dx**2))
    indices=np.concatenate(targets).astype(np.int64)
    if not len(indices):
        raise ConfigurationError('The beam aperture is unresolved on this grid.')
    adjacent=np.concatenate(neighbours).astype(np.int64)
    nodes,inverse=np.unique(adjacent,return_inverse=True)
    # Validate every target's entire stencil, not just occupied crossing links.
    unique=np.unique(indices)
    for oy in (-1,0,1):
        for ox in (-1,0,1):
            ix=unique%grid.nx+ox;iy=unique//grid.nx+oy
            if np.any((ix<=0)|(ix>=grid.nx-1)|(iy<=0)|(iy>=grid.ny-1)):
                raise ConfigurationError('Beam stencil support touches the fixed boundary.')
            xx=(ix+.5)*grid.dx;yy=(iy+.5)*grid.dx
            if np.any((xx<grid.border_width)|(xx>=grid.width-grid.border_width)|
                      (yy<grid.border_width)|(yy>=grid.height-grid.border_width)):
                raise ConfigurationError('Beam stencil support must lie outside the damped border.')
            if np.any(walls[iy,ix]) or np.any(n[iy,ix]!=1) or np.any(gamma[iy,ix]!=0) or np.any(border[iy,ix]!=0):
                raise ConfigurationError('Complete beam stencil support requires n=1, zero damping and no walls.')
    cosines,sines,angular=angular_components(source)
    size=len(nodes)*len(angular)
    # CPU prepared arrays, device copies, transfer staging and transient waveform
    # tensors. This is intentionally a reservation rather than a measured peak.
    estimate=len(indices)*80+size*40+len(nodes)*192+4096
    if estimate>buffer_limit:
        raise ConfigurationError(f'Beam preparation needs {estimate/1024**2:.1f} MiB; source buffer budget exceeded.')
    xx=(nodes%grid.nx+.5)*grid.dx-source.start[0]
    yy=(nodes//grid.nx+.5)*grid.dx-source.start[1]
    r=c*xx+s*yy;transverse=-s*xx+c*yy
    delays=(r[:,None]*cosines+transverse[:,None]*sines).astype(np.float32)
    first,last=float(delays.min()),float(delays.max())
    if source.time.start_time+first<0:
        raise ConfigurationError(f'Beam start time must be at least {-first:.8g}; its earliest retarded support would emit before t=0.')
    frequencies=[source.omega]
    if source.time.mode=='pulse':
        shift=2*math.pi/source.time.duration
        frequencies=[source.omega,source.omega+shift,source.omega-shift]
    phasors=np.empty((len(frequencies),len(nodes)),dtype=np.complex64)
    # Bounded spectral workspace; no spatial incident history is stored.
    for lo in range(0,len(nodes),64):
        for k,freq in enumerate(frequencies):
            phasors[k,lo:lo+64]=(np.exp(-1j*freq*delays[lo:lo+64].astype(np.float64))*angular).sum(axis=1)
    return PreparedBeam(indices,np.concatenate(coefficients).astype(np.float32),inverse.astype(np.int64),
                        delays,angular.astype(np.float32),phasors,source.omega,source.amplitude,source.phase,
                        source.time,source.profile,first,last,estimate)


class DeviceBeam:
    """Solver-owned once-transferred strip data. No field is read or overwritten."""
    def __init__(self, source, device):
        self.source=source
        for name in ('indices','weights','incident_indices','delays','angular_weights'):
            setattr(self,name,torch.tensor(getattr(source,name).copy(),device=device))
        self.real=torch.tensor(source.phasors.real.copy(),device=device)
        self.imag=torch.tensor(source.phasors.imag.copy(),device=device)

    def incident(self,t):
        source=self.source;time=source.time;local=t-time.start_time
        if source.status(t)!='Emitting':
            return None
        if local>source.last_delay and (time.mode=='continuous' or local<source.first_delay+time.duration):
            # All components active: exact harmonic decomposition of the Hann
            # window avoids a per-step node×angle tensor in the pulse interior.
            frequencies=[source.omega];weights=[1.]
            if time.mode=='pulse':
                shift=2*math.pi/time.duration
                frequencies=[source.omega,source.omega+shift,source.omega-shift];weights=[.5,-.25,-.25]
            result=torch.zeros_like(self.real[0])
            for k,(frequency,weight) in enumerate(zip(frequencies,weights)):
                phase=frequency*local+source.phase
                result+=weight*(self.real[k]*math.sin(phase)+self.imag[k]*math.cos(phase))
        else:
            tau=local-self.delays
            result=(time.signal(tau,source.omega,source.phase,torch)*self.angular_weights).sum(dim=1)
        return result*source.amplitude

    def add(self,nxt,t,dt):
        incident=self.incident(t)
        if incident is not None:
            nxt.view(-1).index_add_(0,self.indices,self.weights*incident[self.incident_indices]*dt**2)
