'''
Shape factors for non-spherical precipitates are defined for the following:
    equivalent spherical radius
        For a characteristic length of 1, this gives the radius of a sphere with
        the equivalent volume
    normal radii
        This gives the radii along the three axes that gives a volume of 1
    kinetic factor
        Correction term to the growth rate
    thermo factor
        Correction term to the Gibbs-Thomson coefficient

The default assumption for the KWN model is a spherical precipitate, so
the equivalent radius, kinetic factor and thermo factor all return 1

equivalent radius, normal radii, and kinetic factor for needle, plate and cuboidal taken from
K. Wu, Q. Chen, P. Mason, "Simulation of precipitation kinetics with non-spherical particles"
Journal of Phase Equilibria and Diffusion 39 (2018) 571
doi:10.1007/s11669-018-0644-1

thermo factor taken from
B. Holmedal, E. Osmundsen and Q. Du, "Precipitation of Non-spherical particles in aluminum alloys
part I: Generalization of the Kampmann-Wagner numerical model" Metallurgical and Materials
Transactions A 47A (2016) 581
doi:10.1007/s1161-015-3197-5

The thermo factor is also defined in Wu et al. The differences between these two papers is that
Holmedal et al uses the surface area correction of the particle to modify the Gibbs-Thomson
contribution while Wu et al uses the volume correction

For shapes with aspect ratio, the characteristic length will always be the short axis
Then equivalent spherical radius factor is the factor to multiply the characteristic length to get R_sph
Normal radii can be multiplied by R_sph to get [short, short, long] or [long, long, short] depending on shape
Thermo factor (surface area) can be multiplied by 4*pi*R_sph^2 to get the surface area of the ellipsoid or cuboid
'''
from abc import ABC, abstractmethod
from functools import wraps
from typing import Protocol

import numpy as np

def vectorize_aspect_ratio(signature=None):
    def decorator(func):
        @wraps(func)
        def wrapper(self, ar):
            ar = np.atleast_1d(ar)
            ar[ar < 1] = 1
            f = lambda ar: func(self, ar)
            return np.squeeze(np.vectorize(f, otypes=[np.float32], signature=signature)(ar))
        return wrapper
    return decorator

class ShapeDescription(ABC):
    @abstractmethod
    def eq_radius(self, ar):
        """
        Equivalent spherical radius to give the same volume
        """
        pass

    @abstractmethod
    def normal_radii(self, ar):
        """
        Radius along the 3 axis to give a spherical volume of 1
        """
        pass

    @abstractmethod
    def kinetic_factor(self, ar):
        """
        Kinetic factor to apply to growth rate
        """
        pass

    @abstractmethod
    def thermo_factor(self, ar):
        """
        Thermodynamic factor to apply to Gibbs-Thompson coefficient
        """
        pass

    @staticmethod
    def eccentricity(ar):
        """
        Eccentricity given the aspect ratio
        """
        return np.sqrt(1 - 1/ar**2)

class SphereDescription(ShapeDescription):
    @vectorize_aspect_ratio()
    def eq_radius(self, ar):
        return 1

    @vectorize_aspect_ratio(signature='()->(3)')
    def normal_radii(self, ar):
        return np.cbrt(3/(4*np.pi))*np.ones(3)

    @vectorize_aspect_ratio()
    def kinetic_factor(self, ar):
        return 1

    @vectorize_aspect_ratio()
    def thermo_factor(self, ar):
        return 1

class NeedleDescription(ShapeDescription):
    @vectorize_aspect_ratio()
    def eq_radius(self, ar):
        return np.cbrt(ar)

    @vectorize_aspect_ratio(signature='()->(3)')
    def normal_radii(self, ar):
        scale = np.cbrt(1/ar)
        return np.cbrt(3/(4*np.pi))*np.array([scale, scale, scale*ar])

    @vectorize_aspect_ratio()
    def kinetic_factor(self, ar):
        if ar <= 1:
            return 1
        ecc = self.eccentricity(ar)
        return 2*np.cbrt(ar**2)*ecc / (np.log(1+ecc)-np.log(1-ecc))

    @vectorize_aspect_ratio()
    def thermo_factor(self, ar):
        if ar <= 1:
            return 1
        ecc = self.eccentricity(ar)
        return 1/(2*ar**(2/3)) * (1 + ar/ecc*np.arcsin(ecc))

class PlateDescription(ShapeDescription):
    @vectorize_aspect_ratio()
    def eq_radius(self, ar):
        return np.cbrt(ar**2)

    @vectorize_aspect_ratio(signature='()->(3)')
    def normal_radii(self, ar):
        scale = np.cbrt(1/ar**2)
        return np.cbrt(3/(4*np.pi))*np.array([scale*ar, scale*ar, scale])

    @vectorize_aspect_ratio()
    def kinetic_factor(self, ar):
        if ar <= 1:
            return 1
        ecc = self.eccentricity(ar)
        return ecc*np.cbrt(ar) / (np.pi/2 - np.arccos(ecc))
        #return ecc*np.cbrt(ar) / (np.arccos(0) - np.arccos(ecc))
        #return ecc*np.cbrt(ar) / np.arccos(1/ar)

    @vectorize_aspect_ratio()
    def thermo_factor(self, ar):
        if ar <= 1:
            return 1
        ecc = self.eccentricity(ar)
        return 1/(2*ar**(4/3)) * (ar**2 + 1/(2*ecc)*np.log((1+ecc)/(1-ecc)))

class CuboidalDescription(ShapeDescription):
    @vectorize_aspect_ratio()
    def eq_radius(self, ar):
        return np.cbrt(3*ar/(4*np.pi))

    @vectorize_aspect_ratio(signature='()->(3)')
    def normal_radii(self, ar):
        scale = np.cbrt(1/ar)
        return np.array([scale, scale, scale*ar])

    @vectorize_aspect_ratio()
    def kinetic_factor(self, ar):
        if ar <= 1:
            return 0.1 + 0.5*1.736
        return 0.1*np.exp(-0.091*(ar-1)) + 1.736*np.sqrt(ar**2-1) / (np.cbrt(ar)*np.log(2*ar**2 + 2*ar*np.sqrt(ar**2-1)-1))

    @vectorize_aspect_ratio()
    def thermo_factor(self, ar):
        return (2*ar+1)/(2*np.pi) * (4*np.pi/(3*ar))**(2/3)

# TODO: do we use find_rcrit anywhere
# In the KWN model, we compute the aspect ratio from rcrit, then get the thermo factor from there
# Though I wonder if it's okay to assume that rcrit is small enough to always be spherical
class AspectRatioFunction(Protocol):
    def __call__(self, r: float) -> float:
        ...

def find_rcrit_scalar(shp: ShapeDescription, rcrit_sphere: float, ar_func: AspectRatioFunction) -> float:
    return rcrit_sphere*shp.thermo_factor(ar_func(rcrit_sphere))

def find_rcrit(shp: ShapeDescription, rcrit_sphere: float, ar_func: AspectRatioFunction, rmax: float = None) -> float:
    # objective function is R = R_sphere*thermo_factor(ar_func(r))
    # or R/(R_sphere*thermo_factor) - 1 = 0
    f = lambda r: r/(rcrit_sphere*shp.thermo_factor(ar_func(r))) - 1

    if rmax is None:
        rmax = 10*rcrit_sphere
    ra = rcrit_sphere
    rb = rmax
    fa = f(ra)
    fb = f(rb)

    for i in range(10):
        rmid = (ra+rb)/2
        fmid = f(rmid)
        if fa*fmid >= 0:
            ra = rmid
            fa = fmid
        else:
            rb = rmid
            fb = fmid

    return (rb-ra)/(fb-fa)*(0-fa) + ra