import numpy as np
import scipy.special as ssp

def ohm(lam):
    """
    Supersaturation as a function of lambda
    """
    # note: erfcx(x) = exp(x^2)*erfc(x)
    return 2*lam**2 - 2*np.sqrt(np.pi)*lam**3*ssp.erfcx(lam)

def lamda_low(ohm):
    """
    Lambda when supersaturation approaches 0
    """
    return np.sqrt(ohm/2)

def lambda_high(ohm):
    """
    Lambda when supersaturation approaches 1
    """
    return np.sqrt(3/2*(1-ohm))

class EffectiveDiffusionDistanceLookupTable:
    def __init__(self, n, lam_min, lam_max):
        self.lam = np.logspace(lam_min, lam_max, n)
        self.ohm = ohm(self.lam)
        self.eff_dist = self.ohm/(2*self.lam**2)
        self.ohm = np.concatenate(([0], self.ohm, [1]))
        self.eff_dist = np.concatenate(([1], self.eff_dist, [0]))

def effective_diffusion_distance(ohm):
    """
    Effective diffusion distance given supersaturation
    This gives a constant to be multiplied by the particle radius during growth rate

    The effective diffusion distance is given by
    eps = ohm/2*lambda^2

    Where Q is the super saturation and lambda is given by
    ohm = 2*lambda^2 - 2*lambda^3 * sqrt(pi) * exp(lambda^2) * erfc(lambda)

    We use a lookup table here for efficiency

    Parameters
    ----------
    ohm: supersaturation
        (x - x_P) / (x_M - x_P) where x is matrix composition, x_M is parent composition and x_P is precipitate composition
    """
    return np.interp(ohm, effective_diffusion_distance.table.ohm, effective_diffusion_distance.table.eff_dist)

# function attributes just seem weird, but it effectively allows for "static" variables in functions
# this lets us make this function as a standalone without a class implementation
# values are selected here that give a max error of ~1e-5
# # this is based off sweeping the supersaturation from 0 to 1 at an interval of 1e-5
effective_diffusion_distance.table = EffectiveDiffusionDistanceLookupTable(n=1000, lam_min=-6, lam_max=1)