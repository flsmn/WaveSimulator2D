"""Shared, grid-independent circular/plane lens geometry (local +x optical axis)."""
from dataclasses import dataclass
import math
import numpy as np
from .config import ConfigurationError,finite

CHORD_RELATIVE_TOLERANCE=1e-4
MAX_SURFACE_SEGMENTS=4096


@dataclass(frozen=True)
class LensSurface:
    kind: str = 'plane'
    radius: float | None = None

    def validate(self,aperture):
        finite(aperture,'Lens aperture',positive=True)
        if self.kind=='plane':
            if self.radius is not None:raise ConfigurationError('A plane lens surface has no radius.')
        elif self.kind=='spherical':
            finite(self.radius,'Surface radius')
            if abs(self.radius)<=aperture/2:raise ConfigurationError('Surface radius magnitude must exceed half the aperture.')
        else:raise ConfigurationError('Unknown lens surface type.')
        return self

    def sag(self,height):
        if self.kind=='plane':return 0.
        # Stable near the axis and for nearly flat spheres; no R² overflow.
        ratio=height/self.radius
        return ratio*height/(1+math.sqrt(max(0.,1-ratio*ratio)))


@dataclass(frozen=True)
class Lens:
    x: float = 18.
    y: float = 16.
    aperture: float = 8.
    angle: float = 0.
    refractive_index: float = 1.5
    damping_rate: float = 0.
    geometry_version: str = 'two_surface_v1'
    radius: float | None = None
    thickness: float | None = 2.
    front: LensSurface | None = LensSurface('spherical',12.)
    back: LensSurface | None = LensSurface('spherical',-12.)

    def __post_init__(self):
        for key in ('x','y','angle'):finite(getattr(self,key),'Lens '+key)
        finite(self.aperture,'Lens aperture',positive=True)
        finite(self.refractive_index,'Refractive index',minimum=1)
        if self.refractive_index>4:raise ConfigurationError('Refractive index must be between 1 and 4.')
        finite(self.damping_rate,'Material damping',minimum=0)
        if self.geometry_version=='legacy_biconvex_v1':
            finite(self.radius,'Legacy lens radius',positive=True)
            if self.aperture>=2*self.radius or any(v is not None for v in (self.thickness,self.front,self.back)):
                raise ConfigurationError('Invalid legacy biconvex lens geometry.')
        elif self.geometry_version=='two_surface_v1':
            if self.radius is not None:raise ConfigurationError('A two-surface lens has no legacy radius.')
            finite(self.thickness,'Lens centre thickness',positive=True)
            if not isinstance(self.front,LensSurface) or not isinstance(self.back,LensSurface):
                raise ConfigurationError('A lens needs explicit front and back surfaces.')
            self.front.validate(self.aperture);self.back.validate(self.aperture)
            if not math.isfinite(self.edge_thickness) or self.edge_thickness<=0:
                raise ConfigurationError('Lens surfaces cross or have nonpositive edge thickness.')
        else:raise ConfigurationError('Unknown lens geometry version.')

    @property
    def edge_thickness(self):
        return 0. if self.geometry_version=='legacy_biconvex_v1' else self.thickness+self.back.sag(self.aperture/2)-self.front.sag(self.aperture/2)

    @property
    def minimum_thickness(self):
        # Circular sag differences are monotone in |b|; axis/edge bounds suffice.
        return 0. if self.geometry_version=='legacy_biconvex_v1' else min(self.thickness,self.edge_thickness)

    def surfaces_at(self,b):
        finite(b,'Lens height')
        if abs(b)>self.aperture/2:raise ConfigurationError('Height is outside the lens aperture.')
        if self.geometry_version=='legacy_biconvex_v1':
            offset=math.sqrt(self.radius**2-(self.aperture/2)**2)
            return offset-math.sqrt(self.radius**2-b*b),-offset+math.sqrt(self.radius**2-b*b)
        return -self.thickness/2+self.front.sag(b),self.thickness/2+self.back.sag(b)

    def _surface_vertices(self,surface,vertex,tolerance,max_segments):
        h=self.aperture/2
        if surface.kind=='plane':return [(vertex,-h),(vertex,h)]
        radius=abs(surface.radius)
        span=2*math.asin(h/radius)
        step=4*math.asin(math.sqrt(min(1.,tolerance/radius/2)))
        segments=max(1,math.ceil(span/step)) if step else max_segments+1
        if segments>max_segments:raise ConfigurationError('Lens contour exceeds the surface subdivision budget; increase the declared chord tolerance explicitly.')
        # Uniform angular intervals guarantee R*(1-cos(delta/2)) <= tolerance.
        levels=np.sin(np.linspace(-span/2,span/2,segments+1))*radius
        levels[0],levels[-1]=-h,h
        return [(vertex+surface.sag(float(b)),float(b)) for b in levels]

    def vertices(self,*,chord_tolerance=None,max_segments=MAX_SURFACE_SEGMENTS):
        if self.geometry_version=='legacy_biconvex_v1':return lens_vertices(self.x,self.y,self.radius,self.aperture,self.angle)
        tolerance=CHORD_RELATIVE_TOLERANCE*self.aperture if chord_tolerance is None else chord_tolerance
        finite(tolerance,'Lens chord tolerance',positive=True)
        if type(max_segments) is not int or not 1<=max_segments<=MAX_SURFACE_SEGMENTS:
            raise ConfigurationError('Invalid lens surface segment budget.')
        front=self._surface_vertices(self.front,-self.thickness/2,tolerance,max_segments)
        back=self._surface_vertices(self.back,self.thickness/2,tolerance,max_segments)
        # A common transverse partition keeps interpolated thickness positive:
        # between shared heights, the polygon thickness is a linear interpolation
        # of positive analytic thicknesses. Independent arc chords can cross for
        # very thin menisci even when the underlying circles never intersect.
        levels=sorted({b for _,b in front+back})
        if len(levels)-1>max_segments:raise ConfigurationError('Lens common contour exceeds the surface subdivision budget.')
        front=[(-self.thickness/2+self.front.sag(b),b) for b in levels]
        back=[(self.thickness/2+self.back.sag(b),b) for b in levels]
        c,s=math.cos(self.angle),math.sin(self.angle)
        points=tuple((self.x+a*c-b*s,self.y+a*s+b*c) for a,b in front+back[::-1])
        for point in points:
            for v in point:finite(v,'Lens contour coordinate')
        return points


def lens_vertices(x,y,radius,aperture,angle=0.0):
    """Unchanged legacy biconvex contour, including zero edge thickness."""
    for value,name in ((x,'Lens x'),(y,'Lens y'),(angle,'Lens angle')):finite(value,name)
    finite(radius,'Lens radius',positive=True);finite(aperture,'Lens aperture',positive=True)
    if aperture>=2*radius:raise ConfigurationError('Lens aperture must be smaller than twice its radius.')
    offset=math.sqrt(radius**2-(aperture/2)**2)
    yy=np.linspace(-aperture/2,aperture/2,161)
    left=[(offset-math.sqrt(radius**2-v*v),v) for v in yy]
    right=[(-offset+math.sqrt(radius**2-v*v),v) for v in yy[-2:0:-1]]
    c,s=math.cos(angle),math.sin(angle)
    return tuple((x+a*c-b*s,y+a*s+b*c) for a,b in left+right)
