"""Deterministic cell-centre rasterization, without OpenCV or GUI dependencies."""
from dataclasses import dataclass
import math
import numpy as np
from .config import ConfigurationError, Grid, Material, Source, Wall
from .lenses import Lens,lens_vertices
from .masks import RasterMask,rasterize_mask,resolution_issue,diagonal_contact
from .sources import PreparedSource, PreparedBeam, prepare_beam, SOURCE_BUFFER_LIMIT


@dataclass(frozen=True)
class PreparedScene:
    grid: Grid
    refractive_index: np.ndarray
    material_damping: np.ndarray
    border_damping: np.ndarray
    walls: np.ndarray
    sources: tuple[PreparedSource | PreparedBeam, ...]
    warnings: tuple[str, ...]
    resolution_errors: tuple[str, ...] = ()
    source_buffer_bytes: int = 0


def polygon_mask(grid, vertices):
    # Rasterize only the polygon's padded bounding box; coordinates and the
    # point-in-polygon rule stay bit-for-bit identical to the full-grid path.
    ix0=max(0,math.floor(min(p[0] for p in vertices)/grid.dx)-1)
    iy0=max(0,math.floor(min(p[1] for p in vertices)/grid.dx)-1)
    ix1=min(grid.nx,math.ceil(max(p[0] for p in vertices)/grid.dx)+1)
    iy1=min(grid.ny,math.ceil(max(p[1] for p in vertices)/grid.dx)+1)
    result=np.zeros(grid.shape,dtype=bool)
    if ix0>=ix1 or iy0>=iy1:return result
    x,y=np.meshgrid((np.arange(ix0,ix1)+.5)*grid.dx,(np.arange(iy0,iy1)+.5)*grid.dx)
    inside=np.zeros(x.shape,dtype=bool)
    for (ax, ay), (bx, by) in zip(vertices, vertices[1:] + vertices[:1]):
        if ay != by:
            inside ^= ((ay > y) != (by > y)) & (x < (bx-ax)*(y-ay)/(by-ay)+ax)
    result[iy0:iy1,ix0:ix1]=inside
    return result


def _point_weights(grid, point):
    x, y = point
    b = grid.border_width
    if not b <= x < grid.width-b or not b <= y < grid.height-b:
        raise ConfigurationError("Sources must be inside the usable interior, outside the damped border.")
    gx, gy = x/grid.dx-0.5, y/grid.dx-0.5
    ix, iy = math.floor(gx), math.floor(gy)
    result = []
    for dy in (0,1):
        for dx in (0,1):
            weight = (1-abs(gx-ix-dx))*(1-abs(gy-iy-dy))
            if weight > 1e-12:
                if not 1 <= ix+dx < grid.nx-1 or not 1 <= iy+dy < grid.ny-1:
                    raise ConfigurationError("Source support touches the fixed outer boundary.")
                result.append(((iy+dy)*grid.nx+ix+dx, weight))
    return result


def prepare_scene(grid: Grid, materials=(), walls=(), sources=(), *, source_buffer_limit_bytes=SOURCE_BUFFER_LIMIT):
    if type(source_buffer_limit_bytes) is not int or source_buffer_limit_bytes < 1:
        raise ConfigurationError('Source buffer budget must be a positive integer byte count.')
    n = np.ones(grid.shape, dtype=np.float32)
    gamma = np.zeros(grid.shape, dtype=np.float32)
    warnings = []
    resolution_errors = []
    for material in materials:
        if isinstance(material,RasterMask):
            if material.mode!='material':raise ConfigurationError('A material stream requires material-mode masks.')
            mask=rasterize_mask(grid,material)
            issue=resolution_issue(grid,material)
            if issue:warnings.append(issue)
            n[mask]=material.refractive_index;gamma[mask]=material.damping_rate
            continue
        if not isinstance(material, (Material,Lens)):
            raise ConfigurationError("Invalid material configuration.")
        vertices=material.vertices() if isinstance(material,Lens) else material.vertices
        if any(not 0 <= x <= grid.width or not 0 <= y <= grid.height for x,y in vertices):
            raise ConfigurationError("Materials must lie within the simulation domain.")
        mask = polygon_mask(grid, vertices)
        if isinstance(material,Lens) and material.geometry_version=='two_surface_v1' and material.minimum_thickness<4*grid.dx:
            warnings.append('A lens minimum thickness has fewer than four grid cells; refine the grid and check convergence.')
        if not mask.any():
            warnings.append("A material is smaller than the current grid and is not resolved.")
        n[mask] = material.refractive_index
        gamma[mask] = material.damping_rate  # topmost object replaces both properties
    wall_mask = np.zeros(grid.shape, dtype=bool)
    x, y = np.meshgrid((np.arange(grid.nx)+0.5)*grid.dx, (np.arange(grid.ny)+0.5)*grid.dx)
    for wall in walls:
        if isinstance(wall,RasterMask):
            if wall.mode!='wall':raise ConfigurationError('A wall stream requires wall-mode masks.')
            wall_mask|=rasterize_mask(grid,wall)
            issue=resolution_issue(grid,wall)
            if issue:resolution_errors.append(issue)
            continue
        if not isinstance(wall, Wall) or wall.x < 0 or wall.y < 0 or wall.x+wall.width > grid.width or wall.y+wall.height > grid.height:
            raise ConfigurationError("Walls must lie within the simulation domain.")
        mask = (x >= wall.x) & (x < wall.x+wall.width) & (y >= wall.y) & (y < wall.y+wall.height)
        if not mask.any():
            raise ConfigurationError("A wall is unresolved. Increase resolution or wall thickness.")
        wall_mask |= mask
    if any(isinstance(w,RasterMask) for w in walls):
        contact=diagonal_contact(wall_mask)
        if contact is not None:
            resolution_errors.append(f'Combined walls have a zero-width diagonal contact at grid row {contact[0]}, column {contact[1]}. Thicken/connect walls or widen the opening before Run.')
    edge = np.minimum.reduce((x, y, grid.width-x, grid.height-y))
    border = grid.border_rate * np.clip(1-edge/grid.border_width, 0, 1)**3 if grid.border_width else np.zeros(grid.shape)
    prepared = []
    source_bytes = 0
    for source in sources:
        if not isinstance(source, Source):
            raise ConfigurationError("Invalid source configuration.")
        if source.effective_wavelength / (float(n.max())*grid.dx) < 12:
            warnings.append('Fewer than 12 cells per shortest effective material wavelength (including pulse bandwidth); accuracy is unverified.')
        if source.profile in ('uniform', 'gaussian'):
            beam=prepare_beam(grid,source,n,gamma,border,wall_mask,source_buffer_limit_bytes-source_bytes)
            prepared.append(beam);source_bytes+=beam.buffer_bytes
            continue
        weights = {}
        if source.end is None:
            points = [(source.start, 1.0)]
        else:
            # Reject distant/invalid endpoints and reserve quadrature staging
            # before creating the samples or accumulating sparse weights.
            _point_weights(grid, source.start)
            _point_weights(grid, source.end)
            length = math.dist(source.start, source.end)
            count = max(2, math.ceil(length/grid.dx*2)+1)
            if source_bytes+count*4*64 > source_buffer_limit_bytes:
                raise ConfigurationError('Line quadrature staging exceeds the source buffer budget.')
            points = ((tuple(a+(b-a)*t for a,b in zip(source.start, source.end)), length/(count-1)*(0.5 if i in (0,count-1) else 1)) for i,t in enumerate(np.linspace(0,1,count)))
        for point, measure in points:
            for index, weight in _point_weights(grid, point):
                weights[index] = weights.get(index, 0.0) + weight*measure/grid.dx**2
        indices = np.array(list(weights), dtype=np.int64)
        if wall_mask.ravel()[indices].any():
            raise ConfigurationError("A source overlaps a wall, including its interpolation support.")
        local=PreparedSource(indices, np.array(list(weights.values()), dtype=np.float32), source.omega,
                             source.amplitude, source.phase, source.time, source.profile)
        source_bytes+=local.buffer_bytes
        if source_bytes>source_buffer_limit_bytes:
            raise ConfigurationError('Local source support exceeds the source buffer budget.')
        prepared.append(local)
    # Freeze CPU inputs. A solver always owns its own device copies.
    border=border.astype(np.float32)
    arrays = [n, gamma, border, wall_mask]
    for s in prepared:
        arrays.extend((s.indices, s.weights))
        if isinstance(s,PreparedBeam):
            arrays.extend((s.incident_indices,s.delays,s.angular_weights,s.phasors))
    for array in arrays:
        array.setflags(write=False)
    return PreparedScene(grid, n, gamma, border, wall_mask, tuple(prepared), tuple(dict.fromkeys(warnings)),tuple(dict.fromkeys(resolution_errors)),source_bytes)
