"""Shared analytical lens geometry and ordered rasterization; legacy is exact."""
from dataclasses import FrozenInstanceError
import math
import numpy as np
import pytest
from wave_sim2d.config import Grid,Material,Source
from wave_sim2d.geometry import prepare_scene,lens_vertices
from wave_sim2d.lenses import Lens,LensSurface,MAX_SURFACE_SEGMENTS

PAIRS=[(12,-12),(None,-12),(-12,12),(None,12),(12,16)]


def lens(pair,**kw):
    return Lens(front=LensSurface('spherical',pair[0]) if pair[0] else LensSurface(),
                back=LensSurface('spherical',pair[1]) if pair[1] else LensSurface(),**kw)


@pytest.mark.parametrize('pair',PAIRS)
@pytest.mark.parametrize('angle',[0,math.pi/6,math.pi/2])
def test_analytical_surface_positions_positive_thickness_and_rotation(pair,angle):
    l=lens(pair,angle=angle)
    for b in np.linspace(-4,4,33):
        a1,a2=l.surfaces_at(float(b))
        expected=[(-1 if i==0 else 1)+(r-math.copysign(math.sqrt(r*r-b*b),r) if r else 0) for i,r in enumerate(pair)]
        np.testing.assert_allclose((a1,a2),expected,rtol=0,atol=1e-10)
        assert a2>a1
    points=np.array(l.vertices());c,s=math.cos(angle),math.sin(angle)
    local=(points-[l.x,l.y])@np.array([[c,-s],[s,c]])
    unrotated=np.array(lens(pair,x=0,y=0).vertices())
    np.testing.assert_allclose(local,unrotated,rtol=0,atol=1e-10)
    assert len(points)<=2*(MAX_SURFACE_SEGMENTS+1)
    assert l.minimum_thickness==min(2,l.edge_thickness)


@pytest.mark.parametrize('pair',PAIRS)
def test_chord_deviation_is_bounded_for_both_signed_surfaces(pair):
    l=lens(pair,x=0,y=0);points=np.array(l.vertices());tol=1e-4*l.aperture
    for i,r in enumerate(pair):
        if r is None:continue
        vertex=-1 if i==0 else 1;centre=np.array([vertex+r,0.])
        # Arc vertices lie on their circle; only adjacent points on the same circle qualify.
        circle=np.abs(np.linalg.norm(points-centre,axis=1)-abs(r))<1e-10
        for a,b in zip(points, np.roll(points,-1,axis=0)):
            if abs(np.linalg.norm(a-centre)-abs(r))<1e-10 and abs(np.linalg.norm(b-centre)-abs(r))<1e-10:
                assert abs(r)-np.linalg.norm((a+b)/2-centre)<=tol+1e-10
        assert circle.sum()>=2


def test_flat_limit_signed_sag_budgets_and_invalid_surfaces():
    for r in (1e100,-1e100):
        assert LensSurface('spherical',r).sag(4)==pytest.approx(8/r,rel=1e-14,abs=0)
        assert len(lens((r,-r)).vertices())==4
    with pytest.raises(ValueError,match='subdivision'):lens((12,-12)).vertices(chord_tolerance=1e-15,max_segments=2)
    for kw in ({'thickness':.1},{'thickness':0},{'front':LensSurface('spherical',4)},
               {'front':LensSurface('plane',12)},{'back':LensSurface('spherical',float('inf'))},{'angle':float('nan')}):
        with pytest.raises(ValueError):Lens(**kw)
    with pytest.raises(FrozenInstanceError):Lens().front.radius=13


def test_legacy_vertices_and_all_prepared_coefficients_are_bitwise_unchanged():
    for angle in (0,.3,math.pi/2):
        l=Lens(geometry_version='legacy_biconvex_v1',radius=12,aperture=10,thickness=None,front=None,back=None,angle=angle)
        # Independent preserved old implementation, not a second call into the shared code.
        yy=np.linspace(-5,5,161);offset=math.sqrt(12**2-25)
        a=[(offset-math.sqrt(144-v*v),v) for v in yy]+[(-offset+math.sqrt(144-v*v),v) for v in yy[-2:0:-1]]
        c,s=math.cos(angle),math.sin(angle);old=tuple((18+x*c-y*s,16+x*s+y*c) for x,y in a)
        assert l.vertices()==old==lens_vertices(18,16,12,10,angle)
        grid=Grid();source=Source((6,16))
        before=prepare_scene(grid,[Material(old,1.5,0)],sources=[source]);after=prepare_scene(grid,[l],sources=[source])
        for key in ('refractive_index','material_damping','border_damping','walls'):
            np.testing.assert_array_equal(getattr(before,key),getattr(after,key))
        for key in ('indices','weights'):np.testing.assert_array_equal(getattr(before.sources[0],key),getattr(after.sources[0],key))


def test_shared_contour_material_order_domain_and_thin_feature_warning():
    grid=Grid(dx=.25,nx=128,ny=128,dt=.125)
    first=Lens(damping_rate=.3);second=Lens(refractive_index=2,damping_rate=0)
    scene=prepare_scene(grid,[first,second]);occupied=scene.refractive_index>1
    assert occupied.any() and (scene.refractive_index[occupied]==2).all() and (scene.material_damping[occupied]==0).all()
    assert any('minimum thickness' in w for w in scene.warnings)
    with pytest.raises(ValueError,match='domain'):prepare_scene(grid,[Lens(x=-1)])


def test_thin_meniscus_polygon_cannot_cross_between_independent_arc_samples():
    from wave_sim2d.config import validate_polygon
    l=lens((16,12),thickness=1e-6,x=0,y=0)
    points=l.vertices();validate_polygon(points)
    half=len(points)//2;front,back=points[:half],points[half:][::-1]
    assert all(a[1]==b[1] and b[0]>a[0] for a,b in zip(front,back))
