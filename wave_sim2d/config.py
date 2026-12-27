"""Qt-free numerical configuration. Coordinates are fixed project units."""
from dataclasses import dataclass
import math


class ConfigurationError(ValueError):
    """A scene is invalid and must not replace an active scene."""


class BackendError(RuntimeError):
    """The explicitly requested device is unavailable or failed."""


class NumericalError(RuntimeError):
    """The numerical state is no longer finite; the run cannot continue."""


KERNEL_SCALE = 0.316
MAX_EIGENVALUE = 1.472 / KERNEL_SCALE
MAX_COURANT = 2 / math.sqrt(MAX_EIGENVALUE)


def finite(value, name, minimum=None, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigurationError(f"{name} must be a finite number.")
    if positive and value <= 0 or minimum is not None and value < minimum:
        raise ConfigurationError(f"{name} is outside the permitted range.")
    return value


@dataclass(frozen=True)
class Grid:
    nx: int = 256
    ny: int = 256
    dx: float = 0.125
    dt: float = 0.0625
    border_width: float = 3.0
    border_rate: float = 2.0
    max_axis_cells: int = 4096

    def __post_init__(self):
        if type(self.max_axis_cells) is not int or self.max_axis_cells < 8:
            raise ConfigurationError("Axis budget must be an integer of at least 8 cells.")
        for name in ("nx", "ny"):
            value = getattr(self, name)
            if type(value) is not int or not 8 <= value <= self.max_axis_cells:
                raise ConfigurationError(f"{name} must be an integer between 8 and the configured axis budget ({self.max_axis_cells}).")
        finite(self.dx, "Grid spacing", positive=True)
        finite(self.dt, "Time step", positive=True)
        finite(self.border_width, "Border width", minimum=0)
        finite(self.border_rate, "Border damping", minimum=0)
        if self.border_width * 2 >= min(self.width, self.height):
            raise ConfigurationError("The damped border leaves no usable interior.")
        if self.dt / self.dx >= MAX_COURANT:
            raise ConfigurationError(f"Time step exceeds the stability limit ({MAX_COURANT:.5f} × dx).")

    @property
    def width(self):
        return self.nx * self.dx

    @property
    def height(self):
        return self.ny * self.dx

    @property
    def shape(self):
        return self.ny, self.nx

    @property
    def estimated_bytes(self):
        # Fields, coefficients, force/workspace, two CPU image buffers; excludes torch runtime.
        return self.nx * self.ny * 4 * 18


@dataclass(frozen=True)
class SourceTime:
    mode: str = 'continuous'
    start_time: float = 0.0
    duration: float = 8.0

    def __post_init__(self):
        if self.mode not in ('continuous', 'pulse'):
            raise ConfigurationError('Unknown source time mode.')
        finite(self.start_time, 'Source start time', minimum=0)
        finite(self.duration, 'Pulse duration', positive=True)
        finite(self.start_time+self.duration, 'Source end time')

    def validate(self, wavelength):
        if self.mode == 'pulse' and self.duration < 2*wavelength:
            raise ConfigurationError('Pulse duration must cover at least two carrier periods.')
        return self

    def status(self, t, first_delay=0., last_delay=0.):
        finite(t, 'Simulation time', minimum=0)
        first, last = self.start_time+first_delay, self.start_time+last_delay
        if t < first or self.mode == 'pulse' and t == first:
            return 'Waiting'
        if self.mode == 'pulse' and t >= last+self.duration:
            return 'Finished'
        return 'Emitting'

    def value(self, t, wavelength, phase=0.):
        """Scalar local waveform, with exact compact pulse endpoints."""
        finite(t, 'Signal time')
        finite(wavelength, 'Wavelength', positive=True)
        finite(phase, 'Phase')
        self.validate(wavelength)
        return self.signal(t-self.start_time, 2*math.pi/wavelength, phase)

    def signal(self, tau, omega, phase, ops=None):
        """One temporal definition for scalar local and tensor angular sources."""
        if ops is not None:
            active = tau >= 0 if self.mode == 'continuous' else (tau > 0) & (tau < self.duration)
            value = ops.sin(omega*tau+phase)
            if self.mode == 'pulse':
                value = value*ops.sin(math.pi/self.duration*tau)**2
            return ops.where(active, value, 0.)
        if tau < 0 or self.mode == 'pulse' and not 0 < tau < self.duration:
            return 0.
        value = math.sin(omega*tau+phase)
        return value*math.sin(math.pi*tau/self.duration)**2 if self.mode == 'pulse' else value


@dataclass(frozen=True)
class Source:
    start: tuple[float, float]
    end: tuple[float, float] | None = None
    wavelength: float = 2.0
    amplitude: float = 1.0
    phase: float = 0.0
    profile: str | None = None
    time: SourceTime = SourceTime()
    angle: float = 0.0
    aperture: float = 12.0
    waist_radius: float = 4.0

    def __post_init__(self):
        if self.profile is None:
            object.__setattr__(self, 'profile', 'line' if self.end is not None else 'point')
        if self.profile not in ('point', 'line', 'uniform', 'gaussian'):
            raise ConfigurationError('Unknown spatial source profile.')
        if self.start is None or self.profile == 'line' and self.end is None or self.profile != 'line' and self.end is not None:
            raise ConfigurationError('Only a line source has two endpoints.')
        for point in (self.start, self.end):
            if point is not None:
                if len(point) != 2:
                    raise ConfigurationError("A source position needs x and y.")
                for v in point:
                    finite(v, "Source position")
        finite(self.wavelength, "Wavelength", positive=True)
        finite(self.amplitude, "Amplitude", minimum=0)
        finite(self.phase, "Phase")
        finite(self.omega, 'Source angular frequency', positive=True)
        if not isinstance(self.time, SourceTime):
            raise ConfigurationError('A source needs an immutable SourceTime.')
        self.time.validate(self.wavelength)
        finite(self.angle, 'Source angle')
        finite(self.aperture, 'Source aperture', positive=True)
        finite(self.waist_radius, 'Source waist radius', positive=True)
        if self.profile == 'gaussian' and self.waist_radius < 2*self.wavelength:
            raise ConfigurationError('Gaussian waist radius must be at least two wavelengths.')
        if self.end == self.start:
            raise ConfigurationError("A line source must have distinct endpoints.")

    @property
    def omega(self):
        return 2 * math.pi / self.wavelength

    @property
    def effective_wavelength(self):
        return 1/(1/self.wavelength+4/self.time.duration) if self.time.mode == 'pulse' else self.wavelength

    @property
    def amplitude_semantics(self):
        return {'point': 'integrated_forcing', 'line': 'forcing_per_length',
                'uniform': 'incident_field', 'gaussian': 'incident_field'}[self.profile]


@dataclass(frozen=True)
class Material:
    vertices: tuple[tuple[float, float], ...]
    refractive_index: float = 1.5
    damping_rate: float = 0.0

    def __post_init__(self):
        finite(self.refractive_index, "Refractive index", minimum=1)
        if self.refractive_index > 4:
            raise ConfigurationError("Refractive index must be between 1 and 4.")
        finite(self.damping_rate, "Material damping", minimum=0)
        validate_polygon(self.vertices)


@dataclass(frozen=True)
class Wall:
    x: float
    y: float
    width: float
    height: float

    def __post_init__(self):
        finite(self.x, "Wall x")
        finite(self.y, "Wall y")
        finite(self.width, "Wall width", positive=True)
        finite(self.height, "Wall height", positive=True)


def rectangle(x, y, width, height):
    finite(width, "Rectangle width", positive=True)
    finite(height, "Rectangle height", positive=True)
    return ((x, y), (x + width, y), (x + width, y + height), (x, y + height))


def validate_polygon(vertices):
    if len(vertices) < 3:
        raise ConfigurationError("A material polygon needs at least three vertices.")
    for point in vertices:
        if len(point) != 2:
            raise ConfigurationError("Polygon vertices need x and y.")
        for value in point:
            finite(value, "Polygon coordinate")
    edges = list(zip(vertices, vertices[1:] + vertices[:1]))
    area = sum(a[0] * b[1] - b[0] * a[1] for a, b in edges)
    if abs(area) < 1e-10 or any(a == b for a, b in edges):
        raise ConfigurationError("A polygon must have nonzero area and distinct adjacent vertices.")
    def cross(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
    def on(a, b, c):
        return abs(cross(a,b,c)) < 1e-12 and min(a[0],b[0]) <= c[0] <= max(a[0],b[0]) and min(a[1],b[1]) <= c[1] <= max(a[1],b[1])
    for i, (a,b) in enumerate(edges):
        for j, (c,d) in enumerate(edges):
            if j <= i + 1 or i == 0 and j == len(edges)-1:
                continue
            if cross(a,b,c)*cross(a,b,d) < 0 and cross(c,d,a)*cross(c,d,b) < 0 or on(a,b,c) or on(a,b,d) or on(c,d,a) or on(c,d,b):
                raise ConfigurationError("A polygon must not intersect itself.")
