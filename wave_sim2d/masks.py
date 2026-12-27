"""Validated binary image masks and bounded inverse-transform rasterization."""
from dataclasses import dataclass
import math
import numpy as np
from .config import ConfigurationError,finite


@dataclass(frozen=True)
class RasterMask:
    pixels: np.ndarray  # row 0 is top; independent of the solver grid
    x: float
    y: float
    width: float
    height: float
    angle: float = 0.
    mode: str = 'wall'
    refractive_index: float = 1.5
    damping_rate: float = 0.
    name: str = 'Raster mask'

    def __post_init__(self):
        p=self.pixels
        if not isinstance(p,np.ndarray) or p.ndim!=2 or p.dtype!=np.bool_ or not 1<=min(p.shape)<=max(p.shape)<=2048:
            raise ConfigurationError('A raster mask needs a binary array, at most 2048 pixels per axis.')
        for field in ('x','y','angle'):finite(getattr(self,field),'Mask '+field)
        for field in ('width','height'):finite(getattr(self,field),'Mask '+field,positive=True)
        finite(self.refractive_index,'Mask index',minimum=1)
        finite(self.damping_rate,'Mask damping',minimum=0)
        if self.refractive_index>4 or self.mode not in ('wall','material'):
            raise ConfigurationError('Invalid mask material or mode.')
        owned=p.copy();owned.setflags(write=False)
        object.__setattr__(self,'pixels',owned)

    @property
    def pixel_size(self):return self.width/self.pixels.shape[1],self.height/self.pixels.shape[0]

    def corners(self):
        c,s=math.cos(self.angle),math.sin(self.angle)
        return tuple((self.x+c*a-s*b,self.y+s*a+c*b)
                     for a,b in ((-self.width/2,-self.height/2),(self.width/2,-self.height/2),
                                 (self.width/2,self.height/2),(-self.width/2,self.height/2)))


def rasterize_mask(grid,mask):
    corners=mask.corners()
    if any(not -1e-10<=x<=grid.width+1e-10 or not -1e-10<=y<=grid.height+1e-10 for x,y in corners):
        raise ConfigurationError(f'Mask "{mask.name}" must lie completely inside the domain.')
    result=np.zeros(grid.shape,dtype=bool)
    x0=max(0,math.floor(min(x for x,y in corners)/grid.dx)-1)
    x1=min(grid.nx,math.ceil(max(x for x,y in corners)/grid.dx)+1)
    y0=max(0,math.floor(min(y for x,y in corners)/grid.dx)-1)
    y1=min(grid.ny,math.ceil(max(y for x,y in corners)/grid.dx)+1)
    c,s=math.cos(mask.angle),math.sin(mask.angle)
    # Exact right-angle values avoid platform-dependent boundary roundoff.
    c=0. if abs(c)<1e-14 else c;s=0. if abs(s)<1e-14 else s
    columns=(np.arange(x0,x1)+.5)*grid.dx-mask.x
    ph,pw=mask.pixels.shape
    for lo in range(y0,y1,64):
        hi=min(y1,lo+64)
        rows=((np.arange(lo,hi)+.5)*grid.dx-mask.y)[:,None]
        a=c*columns+s*rows;b=-s*columns+c*rows
        inside=(a>=-mask.width/2)&(a<mask.width/2)&(b>-mask.height/2)&(b<=mask.height/2)
        col=np.floor((a/mask.width+.5)*pw).astype(np.int64)
        row=np.floor((.5-b/mask.height)*ph).astype(np.int64)
        result[lo:hi,x0:x1]=inside&mask.pixels[np.clip(row,0,ph-1),np.clip(col,0,pw-1)]
    return result


def resolution_issue(grid,mask):
    if not mask.pixels.any():return ''
    contact=diagonal_contact(mask.pixels)
    if mask.mode=='wall' and contact is not None:
        return (f'Mask "{mask.name}": diagonal-only wall/opening contact at image row {contact[0]}, column {contact[1]}. '
                'Connect the wall with an edge or paint an opening with positive width; grid refinement cannot repair this pixel contact.')
    # A pixel contains a lattice centre for every translation/rotation when its
    # inscribed radius exceeds the lattice covering radius. The same bound
    # prevents a nine-point link jumping across a full wall pixel.
    required=min(mask.pixel_size)/math.sqrt(2)
    if grid.dx<=required*(1+1e-10):return ''
    return (f'Mask "{mask.name}": pixels/possible wall segments or openings are '
            f'{mask.pixel_size[0]:.5g} × {mask.pixel_size[1]:.5g}; grid dx={grid.dx:.5g}. '
            f'Use dx ≤ {required:.5g} or explicitly reduce mask resolution/enlarge its pixels. '
            'The conservative pixel-resolution check does not certify arbitrary optical accuracy.')


def diagonal_contact(pixels):
    """An alternating 2x2 gives a zero-width wall/free-space corner contact."""
    for lo in range(0,pixels.shape[0]-1,64):
        hi=min(pixels.shape[0]-1,lo+64)
        a=pixels[lo:hi,:-1];b=pixels[lo:hi,1:];c=pixels[lo+1:hi+1,:-1];d=pixels[lo+1:hi+1,1:]
        matches=(a==d)&(b==c)&(a!=b)
        if matches.any():
            row,col=np.argwhere(matches)[0]
            return int(lo+row),int(col)
    return None
