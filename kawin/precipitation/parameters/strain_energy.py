'''
References for strain energy calculations

For cubic and spherical strain energies, Khachaturyan's approximation is used and taken from
K. Wu, Q. Chen, P. Mason, "Simulation of precipitation kinetics with non-spherical particles"
Journal of Phase Equilibria and Diffusion 39 (2018) 571
doi:10.1007/s11669-018-0644-1

For needle and plate-like precipitates, Eshelby's theory is used and taken from
  Matrix elastic constants == precipitate elastic constants
    K. Wu, Q. Chen, P. Mason, "Simulation of precipitation kinetics with non-spherical particles"
    Journal of Phase Equilibria and Diffusion 39 (2018) 571
    doi:10.1007/s11669-018-0644-1
  Matrix elastic constants != precipitate elastic constants
    H.J. Bohm, G.A. Zickler, F.D. Fischer, J. Svoboda, "Role of elastic strain energy in spheroidal
    precipitates revisited" Mechanics of Materials 155 (2021) 103781
    doi:10.1016/j.mechmat.2021.103781

  Integration of Eshelby's tensor over the precipitate uses Lebedev nodes
  V.I. Lebedev, "Quadratures on a sphere" USSR Computational Mathematics and Mathematical
  Physics 16 (1976) 10
  doi:10.1016/0041-5553(76)90100-2

  Some resources on how Eshelby's tensor is derived:
    C. Weinberger, W. Cai and D. Barneet, ME340B Lecture Notes - Elasticity of Microscopic Structures, Stanford Univerity, 2005.

    J. D. Eshelby, “The elastic field outside an ellipsoidal inclusion” Proceedings
    of the Royal Society of London. Series A, Mathematical and Physical Sciences 252 (1959) p. 561
    doi:10.1098/rspa.1959.0173
'''
import itertools
from dataclasses import dataclass
from abc import ABC, abstractmethod
from typing import Protocol
from functools import wraps

import numpy as np
from kawin.precipitation.parameters.shape_factors import ShapeDescription
from kawin.precipitation.parameters.lebedev_nodes import load_points

#Utility functions for tensors
def t2_to_t4(c2):
    '''
    Converts 2nd rank elastic tensor to 4th rank

    Parameters
    ----------
    c : ndarray
        2nd rank elastic tensor

    Returns
    -------
    c4 : ndarray
        4th rank elastic tensor
    '''
    vMap = {
        frozenset({0}): 0,
        frozenset({1}): 1,
        frozenset({2}): 2,
        frozenset({1,2}): 3,
        frozenset({0,2}): 4,
        frozenset({0,1}): 5
        }

    c4 = np.zeros((3,3,3,3))
    for i, j, k, l in itertools.product(range(3), range(3), range(3), range(3)):
        i2 = frozenset({i,j})
        j2 = frozenset({k,l})
        c4[i,j,k,l] = c2[vMap[i2], vMap[j2]]
    return c4

def t4_to_t2(c4):
    '''
    Converts 4th rank elastic tensor to 4nd rank

    Parameters
    ----------
    c4 : ndarray
        4th rank elastic tensor

    Returns
    -------
    c : ndarray
        2nd rank elastic tensor
    '''
    vMap = [[0,0], [1,1], [2,2], [1,2], [0,2], [0,1]]
    c2 = np.zeros((6,6))
    for i, j in itertools.product(range(6), range(6)):
        c2[i,j] = c4[vMap[i][0], vMap[i][1], vMap[j][0], vMap[j][1]]
    return c2

def invert_t4(c4):
    '''
    Inverts 4th rank tensor to give stiffness tensor

    This is done by converting to 2nd rank, inverting, then converting back to 4th rank
    '''
    c2 = t4_to_t2(c4)
    return t2_to_t4(np.linalg.inv(c2))

def vec_to_t2(v):
    '''
    Converts strain/stress vector to 2nd rank tensor

    Parameters
    ----------
    v : 1d array
        Strain/stress vector

    Returns
    -------
    e : ndarray
        2nd rank elastic tensor
    '''
    return np.array([[v[0], v[5], v[4]],
                     [v[5], v[1], v[3]],
                     [v[4], v[3], v[2]]])

def t2_to_vec(c):
    '''
    Converts 2nd rank tensor to vector

    Parameter
    ---------
    c : ndarray
        3x3 tensor

    Returns
    -------
    v : 1darray
        Strain/stress vector
    '''
    return np.array([c[0,0], c[1,1], c[2,2], c[1,2], c[0,2], c[0,1]])

def rotate_t2(rot, tensor):
    '''
    Rotates a 2nd rank tensor
    T_ij = r_il * r_jk * T_lk

    Parameters
    ----------
    tensor : ndarray
        2nd rank tensor to rotate (3x3 array)
    '''
    return np.tensordot(rot,
            np.tensordot(rot, tensor, axes=(1,1)), axes=(1,1))

def rotate_t4(rot, tensor):
    '''
    Rotates a 4th rank tensor
    T_ijkl = r_im * r_jn * r_ok * r_lp * T_mnop

    Parameters
    ----------
    tensor : ndarray
        4th rank tensor to rotate (3x3x3x3 array)
    '''
    return np.tensordot(rot,
            np.tensordot(rot,
            np.tensordot(rot,
            np.tensordot(rot, tensor, axes=(1,3)), axes=(1,3)), axes=(1,3)), axes=(1,3))

def elastic_constants_to_t2(c11, c12, c44):
    '''
    Creates elastic tensor from c11, c12 and c44 constants assuming isotropic system

    Parameters
    ----------
    c11 : float
    c12 : float
    c44 : float
    '''
    c = np.zeros((6, 6))
    c[0,0] = c[1,1] = c[2,2] = c11
    c[0,1] = c[0,2] = c[1,0] = c[1,2] = c[2,0] = c[2,1] = c12
    c[3,3] = c[4,4] = c[5,5] = c44
    return c

def moduli_to_t2(E = None, nu = None, G = None, lam = None, K = None, M = None):
    '''
    Set elastic tensor by defining at least two of the moduli
    Everything will be converted to E, nu and G
    If more than two parameters are defined, then the following priority will be used:
    E - Youngs modulus
    nu - Poisson's ratio
    G - shear modulus
    lam - Lame's first parameter
    K - bulk modulus
    M - P-wave modulus

    NOTE: There's gotta be a better way to implement the conversions
    '''
    # Combinations
    # E-nu -> E,G,nu
    # E-G -> E,G,nu
    # E-lam -> E,nu -> E,G,nu
    # E-K -> E,nu -> E,G,nu
    # E-M -> E,nu -> E,G,nu
    # nu-G -> E,G,nu
    # nu-lam -> E,nu -> E,G,nu
    # nu-K -> E,nu -> E,G,nu
    # nu-M -> E,nu, -> E,G,nu
    # G-lam -> E,G -> E,G,nu
    # G-K -> E,G -> E,G,nu
    # G-M -> E,G, E,G,nu
    # lam-K -> E,nu -> E,G,nu
    # lam-M -> E,nu -> E,G,nu
    # K-M -> E,nu -> E,G,nu
    if E:
        if nu:
            G = E / (2 * (1 + nu))
        elif G:
            nu = E / (2 * G) - 1
        elif lam:
            R = np.sqrt(E**2 + 9*lam**2 + 2*E*lam)
            nu = 2*lam / (E + lam + R)
            G = (E - 3*lam + R) / 4
        elif K:
            nu = (3*K - E) / (6*K)
            G = 3*K*E / (9*K - E)
        elif M:
            S = np.sqrt(E**2 + 9*M**2 - 10*E*M)
            nu = (E - M + S) / (4*M)
            G = (3*M + E - S) / 8
    elif nu:
        if G:
            E = 2*G*(1 + nu)
        elif lam:
            E = lam * (1 + nu) * (1 - 2*nu) / nu
            G = lam * (1 - 2*nu) / (2*nu)
        elif K:
            E = 3*K*(1 - 2*nu)
            G = 3*K*(1 - 2*nu) / (2*(1 + nu))
        elif M:
            E = M * (1 + nu) * (1 - 2*nu) / (1 - nu)
            G = M * (1 - 2*nu) / (2 * (1 - nu))
    elif G:
        if lam:
            E = G * (3*lam + 2*G) / (lam + G)
            nu = lam / (2*(lam + G))
        elif K:
            E = 9*K*G / (3*K + G)
            nu = (3*K - 2*G) / (2*(3*K + G))
        elif M:
            E = G * (3*M - 4*G) / (M - G)
            nu = (M - 2*G) / (2*M - 2*G)
    elif lam:
        if K:
            E = 9*K*(K - lam) / (3*K - lam)
            G = 3*(K - lam) / 2
            nu = lam / (3*K - lam)
        elif M:
            E = (M - lam) * (M + 2*lam) / (M + lam)
            G = (M - lam) / 2
            nu = lam / (M + lam)
    elif K:
        if M:
            E = 9*K*(M - K) / (3*K + M)
            G = 3*(M - K) / 4
            nu = (3*K - M) / (3*K + M)

    s = np.zeros((6,6))
    s[0,0], s[1,1], s[2,2] = 1/E, 1/E, 1/E
    s[3,3], s[4,4], s[5,5] = 1/G, 1/G, 1/G
    s[0,1], s[0,2], s[1,0], s[1,2], s[2,0], s[2,1] = -nu/E, -nu/E, -nu/E, -nu/E, -nu/E, -nu/E
    return np.linalg.inv(s)

def validate_t4(t, name):
    t = np.array(t)
    if t.shape == (6,6):
        t2 = t
        t4 = t2_to_t4(t2)
    elif t.shape == (3,3,3,3):
        t4 = t
        t2 = t4_to_t2(t4)
    else:
        raise ValueError(f"{name} must be 2nd rank tensor (6,6) or 4th rank tensor (3,3,3,3). Got shape {t.shape}")
    return t2, t4

def validate_t2(t, name):
    t = np.array(t)
    #If scalar, then apply to all 3 axis
    if t.ndim == 0:
        t = t*np.identity(3)
    #If array of length 3, then apply stress along each index to corresponding axis
    elif t.shape == (3,):
        t = np.array(
            [[t[0], 0, 0],
            [0, t[1], 0],
            [0, 0, t[2]]]
            )
    #Else, assume it's a tensor
    elif t.shape == (3,3):
        t = t
    else:
        raise ValueError(f"{name} must be a scalar, length 3 vector, or a 2nd rank tensor (3,3). Got shape {t.shape}")
    return t

# Only parameters needed is cmat and eigenstrain.
# cprec is used in the Bohm model
# applied_stress and applied_strain is used in the applied stress model (in fact we don't even need applied_stress, only applied_strain)
class MatrixElasticParameters:
    def __init__(
            self,
            cmat,
            applied_stress = None):
        self.cmat_t2, self.cmat_t4 = validate_t4(cmat, "cmat")

        # TODO: we don't really use this since the assumptions are quite messy
        # For one, I only have a solution for the ellipsoidal strain energy with cmat == cprec
        # But also, this assumes that the orientation of the precipitation with respect to the applied
        # stress is always constant. This is obviously not true in the general case. I think the best
        # solution for that would be to have a orientation distribution of precipitations then integerate
        # along all orientations to get an average applied strain on a precipitate
        if applied_stress is None:
            self.applied_stress = np.zeros((3,3))
            self.applied_strain = np.zeros((3,3))
        else:
            self.applied_stress = validate_t2(applied_stress, "applied_stress")
            flat_stress = t2_to_vec(self.applied_stress)
            flat_strain = np.matmul(np.linalg.inv(self.cmat_t2), flat_stress)
            self.applied_strain = vec_to_t2(flat_strain)

def vectorize_strain_energy(func):
    @wraps(func)
    def wrapper(self, params, radius):
        f = lambda r: func(self, params, r)
        return np.squeeze(np.vectorize(f, otypes=[np.float32], signature='(3)->()')(radius))
    return wrapper

class StrainEnergyDescription(ABC):
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if 'compute' in cls.__dict__:
            cls.compute = vectorize_strain_energy(cls.__dict__['compute'])

    @abstractmethod
    def compute(self, params: MatrixElasticParameters, radius: list[float]):
        pass

class ConstantStrainEnergy(StrainEnergyDescription):
    def __init__(self, energy):
        # J/m3
        self.energy = energy

    def compute(self, params: MatrixElasticParameters, radius: list[float]):
        return 4*np.pi/3 * np.prod(radius)*self.energy

def khachaturyan(I1: float, I2: float, radius: list[float], c: np.ndarray, eigenstrain: float) -> float:
    """
    Khachaturyan's approximation for strain energy of spherical and cuboidal precipitates
    """
    V = 4*np.pi/3 * np.prod(radius)
    A1 = 2 * (c[0,0] - c[0,1]) / c[0,0]
    A1 -= 12 * (c[0,0] + 2 * c[0,1]) * (c[0,0] - c[0,1] - 2 * c[3,3]) / (c[0,0] * (c[0,0] + c[0,1] + 2*c[3,3])) * I1
    A2 = -54 * (c[0,0] + 2 * c[0,1]) * (c[0,0] - c[0,1] - 2 * c[3,3])**2 / (c[0,0] * (c[0,0] + c[0,1] + 2 * c[3,3]) * (c[0,0] + 2 * c[0,1] + 4 * c[3,3])) * I2
    return 0.5 * (c[0,0] + 2 * c[0,1]) * (A1 + A2) * eigenstrain[0,0]**2 * V

class SphericalStrainEnergy(StrainEnergyDescription):
    def __init__(self, eigenstrain: float):
        self.eigenstrain = eigenstrain

    def compute(self, params: MatrixElasticParameters, radius: list[float]):
        return khachaturyan(1/15, 1/105, radius, params.cmat_t2, self.eigenstrain)

class CuboidalStrainEnergy(StrainEnergyDescription):
    def compute(self, params: MatrixElasticParameters, radius: list[float]):
        return khachaturyan(0.006931, 0.000959, radius, params.cmat_t2, self.eigenstrain)

class EllipsoidalStrainEnergyBase(StrainEnergyDescription):
    def __init__(self, eigenstrain, lebedev_order = 131):
        self.eigenstrain = validate_t2(eigenstrain, "eigenstrain")
        self.set_lebedev_integration(lebedev_order)
        self.da = np.pi/2

    def set_lebedev_integration(self, order = 131):
        self.mid_phi_grid, self.mid_theta_grid, self.mid_weights = load_points(order)
        self.n = EllipsoidalStrainEnergy.normal_vector(self.mid_phi_grid, self.mid_theta_grid)

    @staticmethod
    def normal_vector(phi, theta):
        """
        Unit normal vector of sphere

        Parameters
        ----------
        phi - azimuthal angle
        theta - polar angle
        """
        return np.array([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)])

    @staticmethod
    def beta(a, b, c, phi, theta):
        """
        Distance from center to surface of ellipsoid

        Parameters
        ----------
        a, b, c - radii of ellipsoid along x,y,z axes
        phi, theta - azimuthal, polar angle
        """
        return np.sqrt(((a*np.cos(phi))**2 + (b*np.sin(phi))**2)*np.sin(theta)**2 + (c*np.cos(theta))**2)

    @staticmethod
    def ohm(n, c4):
        """
        Ohm term for general system

        Ohm_ij = inverse(C_iklj * n_k * n_l)
        """
        inv_ohm = np.tensordot(c4, np.tensordot(n, n, axes=0), axes=[[1,2], [0,1]])
        return np.linalg.inv(inv_ohm)

    @staticmethod
    def quick_inverse(m):
        """
        Hard coded inverse of m which is of shape (3,3,n)

        numpy inv is more optimized for larger matrices, but can be slower for small
        matrices such as a 2x2 or 3x3. We can take advantage of 3x3 matrices having a computable
        inverse to make it faster

        NOTE: this only works since we know that m has a shape of (3,3,n) and is only composed of real numbers

        This function can probably be a bit more efficient, but quick
        profiling on sphInt gives around a 35x speedup compared to doing
        np.transpose(np.linalg.inv(np.transpose(m, (2,0,1))), (1,2,0))
        where the slowdown was in np.linalg.inv

        For matrix:
            |  a  b  c  |
            |  d  e  f  |
            |  g  h  i  |

        Inverse is defined as:
            |  ei-fh  fg-di  dh-eg  |          |  A  B  C  |
            |  ch-bi  ai-cg  bg-ah  | / det -> |  D  E  F  | / det
            |  bf-ce  cd-af  ae-bd  |          |  G  H  I  |
            Where det = aA + bB + cC
        """
        a, b, c, d, e, f, g, h, i = m[0,0], m[0,1], m[0,2], m[1,0], m[1,1], m[1,2], m[2,0], m[2,1], m[2,2]
        A = e*i - f*h
        B = f*g - d*i
        C = d*h - e*g
        D = c*h - b*i
        E = a*i - c*g
        F = b*g - a*h
        G = b*f - c*e
        H = c*d - a*f
        I = a*e - b*d
        det = a*A + b*B + c*C
        return np.array([[A, B, C], [D, E, F], [G, H, I]]) / det

    def spherical_integral(self, radius, c4):
        """
        Faster version of calculating the Dijkl, which avoids
        using a for loop to iterate across phi and theta
        """
        #Normal vector (1 x 3 x n) where n is number of integration points
        n = self.normal_vector(self.mid_phi_grid, self.mid_theta_grid)
        nexp = np.expand_dims(n, axis=0)

        #n_i*n_j for each grid point (n x 3 x 1) x (n x 1 x 3) = (n x 3 x 3) -> (3 x 3 x n)
        nprod = np.matmul(np.transpose(nexp, (2,1,0)), np.transpose(nexp, (2,0,1))).transpose((1,2,0))

        #End term inside integral = sin(theta) / beta**3
        #endTerm = np.sin(self.midThetaGrid) / self._beta(self.r[0], self.r[1], self.r[2], self.midPhiGrid, self.midThetaGrid)**3
        end_term = 1 / self.beta(radius[0], radius[1], radius[2], self.mid_phi_grid, self.mid_theta_grid)**3

        #Ohm term (Ohm_ij = inverse(C_iklj * n_k * n_l))
        #For all grid points (Ohm_ijn = inverse(C_iklj) * nProd_kln)
        inv_ohm = np.tensordot(c4, nprod, axes=[[1,2], [0,1]])

        ohm = self.quick_inverse(inv_ohm)

        #Tensor product (D_ijkl = intergral(ohm_ij * n_k * n_l * endTerm))
        #For summing over grid points (D_ijkl = ohm_ij * nProd_kln * endTerm_n)
        d = np.tensordot(ohm, np.multiply(nprod, end_term * self.mid_weights), axes=[[2], [2]])

        #Multiply by differential area and across the 8 quadrants
        return 8*d*self.da

    def Dijkl(self, radius, c4):
        """
        Dijkl term from Eshelby's theory
        """
        return -np.prod(radius)/(4*np.pi)*self.spherical_integral(radius, c4)

    def Sijmn(self, D, c4):
        """
        S_ijnm = -0.5*C_lkmn*(D_iklj + D_jkli)
        """
        S = -0.5*np.tensordot(c4, D+np.transpose(D, (3,1,2,0)), axes=[[0,1], [2,1]])
        # The tensor product gives S_mnij so we'll need to transpose it
        return np.transpose(S, (2,3,0,1))

    @staticmethod
    def multiply(a, b):
        """
        Multiplies 2 tensors
        4th x 2nd -> c_ij = a_ijkl * b_kl
        4th x 4th -> c_ijkl = a_ijmn * b_mnkl
        """
        return np.tensordot(a, b, axes=[[2,3], [0,1]])

    @staticmethod
    def strain_energy(stress, strain, V):
        """
        u = -0.5 * V * sigma_ij * strain_ij
        """
        return -0.5*V*np.sum(stress*strain)

    # additional methods for verifying that the general methods reduce to these species cases
    # for cubic crystal symmetry
    # TODO: where is this from?
    @staticmethod
    def test_xi(c2):
        return (c2[0,0] - c2[0,1] - 2*c2[3,3]) / c2[3,3]

    @staticmethod
    def test_D(c2, n):
        d = c2[0,0]
        d += EllipsoidalStrainEnergyBase.test_xi(c2)*(c2[0,0] + c2[0,1])*((n[0]*n[1])**2 + (n[0]*n[2])**2 + (n[1]*n[2])**2)
        d += EllipsoidalStrainEnergyBase.test_xi(c2)**2 * (c2[0,0] + 2*c2[0,1] + c2[3,3])*(n[0]*n[1]*n[2])**2
        return d

    @staticmethod
    def test_ohm_cubic(params: MatrixElasticParameters, n):
        c2 = params.cmat_t2
        c4 = params.cmat_t4
        xi = EllipsoidalStrainEnergyBase.test_xi(c2)
        D = EllipsoidalStrainEnergyBase.test_D(c2, n)
        ohm = np.zeros((3,3))
        jk = [(1,2), (0,2), (0,1)]
        for i in range(3):
            for j in range(3):
                if i == j:
                    jn, k = jk[i]
                    ohm[i,i] = (c2[3,3] + (c2[0,0]-c2[3,3])*(n[jn]**2 + n[k]**2) + xi*(c2[0,0]+c2[0,1])*(n[jn]*n[k])**2) / (c2[3,3]*D)
                else:
                    k = 3 - (i + j)
                    ohm[i,j] = -(c2[0,1] + c2[3,3])*(1 + xi*n[k]**2)*n[i]*n[j] / (c2[3,3]*D)

        return ohm

class EllipsoidalStrainEnergy(EllipsoidalStrainEnergyBase):
    def compute(self, params: MatrixElasticParameters, radius: list[float]):
        """
        Strain energy of ellipsoidal particle
        """
        V = 4*np.pi/3 * np.prod(radius)
        S = self.Sijmn(self.Dijkl(radius, params.cmat_t4), params.cmat_t4)
        stress = self.multiply(params.cmat_t4, self.multiply(S, self.eigenstrain) - self.eigenstrain)
        return self.strain_energy(stress, self.eigenstrain, V)

    def compute_2nd_rank(self, params: MatrixElasticParameters, radius: list[float]):
        """
        Alternative method of strain energy on ellipsoidal particle using 2nd rank tensors
        This isn't intended to be ran in the precipitate model, but is used for a sanity check on the
        main implementation
        """
        V = 4*np.pi/3 * np.prod(radius)
        S = t4_to_t2(self.Sijmn(self.Dijkl(radius, params.cmat_t4), params.cmat_t4))
        eigflat = t2_to_vec(self.eigenstrain)
        mult_term = np.matmul(params.cmat_t2, S - np.eye(6))
        return -0.5*V*np.matmul(eigflat, np.matmul(mult_term, eigflat))

class EllipsoidalStrainEnergyBohm(EllipsoidalStrainEnergyBase):
    def __init__(self, eigenstrain, cprec, lebedev_order = 131):
        super().__init__(eigenstrain, lebedev_order)
        self.cprec_t2, self.cprec_t4 = validate_t4(cprec, "cprec")

    def compute(self, params: MatrixElasticParameters, radius: list[float]):
        """
        Strain energy of particle for when matrix and precipitate phases have different elastic tensors
        """
        V = 4*np.pi/3 * np.prod(radius)
        S = self.Sijmn(self.Dijkl(radius, params.cmat_t4), params.cmat_t4)
        inv_term = invert_t4(self._multiply(self.cprec_t4 - params.cmat_t4, S) + params.cmat_t4)
        mult_term = self._multiply(inv_term, self.cprec_t4)
        stress_C = self._multiply(params.cmat_t4, self._multiply(self._multiply(S, mult_term), self.eigenstrain))
        stress_0 = self._multiply(params.cmat_t4, self._multiply(mult_term, self.eigenstrain))
        return self.strain_energy(stress_C-stress_0, self.eigenstrain, V)

    def compute_2nd_rank(self, params: MatrixElasticParameters, radius: list[float]):
        """
        Alternative method of strain energy on ellipsoidal particle using 2nd rank tensors
        This isn't intended to be ran in the precipitate model, but is used for a sanity check on the
        main implementation
        """
        V = 4*np.pi/3 * np.prod(radius)
        S = t4_to_t2(self.Sijmn(self.Dijkl(radius, params.cmat_t4), params.cmat_t4))
        eigflat = t2_to_vec(self.eigenstrain)
        inv_term = np.linalg.inv(np.matmul(self.cprec_t2 - self.cmat_t2, S) + self.cmat_t2)
        mult_term = np.matmul(inv_term, self.cprec_t2)
        stress_C = np.matmul(self.cmat_t2, np.matmul(np.matmul(S, mult_term), eigflat))
        stress_0 = np.matmul(self.cmat_t2, np.matmul(mult_term, eigflat))
        return -0.5*V*np.matmul(eigflat, stress_C - stress_0)

class AspectRatioFunction(Protocol):
    def __call__(self, rsph: list[float], gamma: float) -> list[float]:
        ...

def vectorize_aspect_ratio_solver(func):
    @wraps(func)
    def wrapper(self, rsph, *args, **kwargs):
        f = lambda rsph: func(self, rsph, *args, **kwargs)
        return np.squeeze(np.vectorize(f, otypes=[np.float32])(rsph))
    return wrapper

class ConstantAspectRatio:
    def __init__(self, aspect_ratio = 1):
        self.aspect_ratio = aspect_ratio

    @vectorize_aspect_ratio_solver
    def __call__(self, rsph: float, gamma: float) -> float:
        return self.aspect_ratio

class AspectRatioSolver(ABC):
    def __init__(self, strain: StrainEnergyDescription, params: MatrixElasticParameters, shape: ShapeDescription):
        self.strain = strain
        self.params = params
        self.shape = shape

    @abstractmethod
    def compute(self, rsph, gamma):
        ...

    @vectorize_aspect_ratio_solver
    def __call__(self, rsph: float, gamma: float) -> float:
        return self.compute(rsph, gamma)

class GoldenRatioSearchAspectRatio(AspectRatioSolver):
    def __init__(self, strain: StrainEnergyDescription, params: MatrixElasticParameters, shape: ShapeDescription, ar_min = 1.00001, ar_max = 100):
        super().__init__(strain, params, shape)
        self.ar_min = ar_min
        self.ar_max = ar_max

    def compute(self, rsph, gamma):
        f = lambda ar: self.strain.compute(self.params, self.shape.normal_radii(ar))*(4/3)*np.pi*rsph**3 + gamma*self.shape.thermo_factor(ar)*4*np.pi*rsph*2
        return self.gr_search(f)

    def gr_search(self, f):
        tol = 1e-3
        invphi = (np.sqrt(5)-1)/2
        invphi_2 = (3-np.sqrt(5))/2
        h = b-a
        c, d = a+invphi_2*h, a+invphi*h
        fc, fd = f(c), f(d)

        for i in range(15):
            if fc < fd:
                b, d, fd = d, c, fc
                h *=invphi
                c = a+invphi_2*h
                fc = f(c)
            else:
                a, c, fc = c, d, fd
                h *= invphi
                d = a+invphi*h
                fd = f(d)

        return (c+d)/2

class LinearSearchAspectRatio(AspectRatioSolver):
    def __init__(self, strain: StrainEnergyDescription, params: MatrixElasticParameters, shape: ShapeDescription, resolution = 0.01, cache_range = 5):
        super().__init__(strain, params, shape)
        self.cache_range = cache_range
        self.cache_intervals = int(1/resolution)
        self.clear_cache()

    def clear_cache(self):
        self.aspect_ratios = None
        self.normalized_energies = None
        self.interfacial_factors = None

    def update_cache(self):
        if self.aspect_ratios is None:
            self.aspect_ratios = np.linspace(1 + 1/self.cache_intervals, 1+self.cache_range, int(self.cache_range*self.cache_intervals))
            self.norm_energies = self.strain.compute(self.params, self.shape.normal_radii(self.aspect_ratios))
            self.interfacial_factors = self.shape.thermo_factor(self.aspect_ratios)
        else:
            added_aspect_ratios = np.linspace(self.aspect_ratios[-1] + 1/self.cache_intervals, self.aspect_ratios[-1] + self.cache_range, int(self.cache_range*self.cache_intervals))
            added_norm_energies = self.strain.compute(self.params, self.shape.normal_radii(added_aspect_ratios))
            added_interfacial_factors = self.shape.thermo_factor(added_aspect_ratios)
            self.aspect_ratios = np.concatenate((self.aspect_ratios, added_aspect_ratios))
            self.norm_energies = np.concatenate((self.norm_energies, added_norm_energies))
            self.interfacial_factors = np.concatenate((self.interfacial_factors, added_interfacial_factors))

    def compute(self, rsph, gamma):
        if self.aspect_ratios is None:
            self.update_cache()

        v = 4/3*np.pi*rsph**3
        a = 4*np.pi*rsph**2
        eq_ar = self.aspect_ratios[np.argmin(v*self.norm_energies + a*gamma*self.interfacial_factors)]

        if eq_ar > self.aspect_ratios[int(-self.cache_intervals/4)]:
            self.update_cache()
            eq_ar = self.aspect_ratios[np.argmin(v*self.norm_energies + a*gamma*self.interfacial_factors)]

        return eq_ar