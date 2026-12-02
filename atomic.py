import os
import numpy             as np

from astropy.io            import ascii
from doppler               import calcvel
from doppler               import calcwave
from astropy               import units as u
from astropy.modeling.functional_models import Voigt1D


# The atomic class defines the database of atomic transitions from Verner, Barthel, & Tytler and Morton.
######################################################
# User inputs for __init__ to define the class:
#        self.basedir = string location of database
#        wlo          = Lowest  wavelength for the spectrum (Angstroms)
#        whi          = Highest wavelength for the spectrum (Angstroms)
#        minlox       = Minimum Line Observability Index (Hellsten et al) to keep transitions
#
######################################################
# __init__ sets the following:
#        self.species = Species name (no spaces)
#        self.wave    = Transition wavelength (Angstroms)
#        self.f       = Transition oscillator strength
#        self.gamma   = Transition natural broadening parameter
#        self.ip      = Ion ionization potential
#        self.anum    = Atomic number
#        self.ion     = Ion stange (1=neutral, 2=singly ionized, etc.)
#        self.abund   = Elemental abundance (12 + [X/H]) from Asplund et al.
#        self.amass   = Atomic mass (u)
#        self.lox     = Line Observability Index = self.abund + np.log10(self.f*self.wave + 1.0e-30)
#        self.nion    = Number of unique ions in database
#        self.idx     = Index of the first occurence of each unique ion in the database (coresponding to the strongest transition)
#        self.specstr = Species name (w/ spaces)
#        self.flam    = self.f * self.wave
#
###############################################################################################
#    def getspecies:
#        Input: anum = Atomic Number
#               ion  = Ion stage
#        Return: array of indices corresponding to all transition of that anum and ion
#
###############################################################################################
#    def atomstr:
#        Input: anum = Atomic Number
#        Return: String of the element period table symbol
#
###############################################################################################
#    def ionstr
#        Input: inum = Ion stage
#        Return: String with ocrresponding Roman numberal (for spectroscopist notation)
#
###############################################################################################

class atomic:
    ###############################################################################################

    def __init__(self,
                 basedir,
                 wlo,
                 whi,
                 minlox=8.5,
                 ntabs = 0
                 ):
        datfile = "atoms4.dat"
        self.minlox = minlox
        if (os.path.exists(basedir+"/"+datfile)):
            data = ascii.read(basedir+"/"+datfile,format='no_header')
            self.species = np.copy(data['col1'])
            self.wave    = np.copy(data['col2']) * u.Angstrom
            self.f       = np.copy(data['col3'])
            self.gamma   = np.copy(data['col4']) / u.s #units????
            self.ip      = np.copy(data['col5']) * u.eV
            self.anum    = np.copy(data['col6'])
            self.ion     = np.copy(data['col7'])
            self.abund   = np.copy(data['col8'])
            self.amass   = np.copy(data['col9']) * u.u

            self.lox = self.abund + np.log10(self.f*self.wave.value + 1.0e-30)

            ldx = np.extract((self.lox > minlox) & (self.wave > wlo) & (self.wave < whi) & (self.ip >= 13.5 * u.eV), range(self.wave.size))

            self.species = self.species[ldx]
            self.wave    = self.wave[ldx]
            self.f       = self.f[ldx]
            self.gamma   = self.gamma[ldx]
            self.ip      = self.ip[ldx]
            self.anum    = self.anum[ldx]
            self.ion     = self.ion[ldx]
            self.abund   = self.abund[ldx]
            self.amass   = self.amass[ldx]
            self.lox     = self.lox[ldx]
            self.lsdx    = np.argsort(self.lox)

            ions,idx = np.unique(100*self.anum + self.ion, return_index=True)
            self.ions = ions
            self.nion = ions.size
            self.idx = idx

            self.specstr = np.copy(self.species)
            self.plusstr = np.copy(self.species)
            for i in range(self.species.size):
                self.specstr[i] = self.atomstr(self.anum[i])+' '+self.ionstr(self.ion[i])
                plusses = ''
                if self.ion[i] == 1:
                    plusses = ''
                else:
                    plusses += '+'
                    if self.ion[i] > 2:
                        plusses += f"{self.ion[i]-1}"
                self.plusstr[i]  = self.atomstr(self.anum[i])+plusses

            self.flam = self.f * self.wave

        else:
            print("\t" * ntabs + basedir+'/'+datfile," does not exist")

        datfile = "photo.dat"
        if (os.path.exists(basedir+"/"+datfile)):
          data = ascii.read(basedir+"/"+datfile,format='no_header')
          self.photo_Z     = data['col1']
          self.photo_N     = data['col2']
          self.photo_E_th  = data['col3'] * u.eV
          self.photo_E_max = data['col4'] * u.eV
          self.photo_E_0   = data['col5'] * u.eV
          self.photo_sig_0 = data['col6'] * u.Mbarn
          self.photo_y_a   = data['col7']
          self.photo_p     = data['col8']
          self.photo_y_w   = data['col9']
          self.photo_y_0   = data['col10'] * u.eV
          self.photo_y_1   = data['col11']
        else:
            print("\t" * ntabs + basedir+'/'+datfile," does not exist")

    ###############################################################################################
    def atomstr(self,
                anum
                ):
      if anum == 1:
        return 'H'
      elif anum == 2:
        return 'He'
      elif anum == 3:
        return 'Li'
      elif anum == 4:
        return 'Be'
      elif anum == 5:
        return 'B'
      elif anum == 6:
        return 'C'
      elif anum == 7:
        return 'N'
      elif anum == 8:
        return 'O'
      elif anum == 9:
        return 'F'
      elif anum == 10:
        return 'Ne'
      elif anum == 11:
        return 'Na'
      elif anum == 12:
        return 'Mg'
      elif anum == 13:
        return 'Al'
      elif anum == 14:
        return 'Si'
      elif anum == 15:
        return 'P'
      elif anum == 16:
        return 'S'
      elif anum == 17:
        return 'Cl'
      elif anum == 18:
        return 'Ar'
      elif anum == 19:
        return 'K'
      elif anum == 20:
        return 'Ca'
      elif anum == 21:
        return 'Sc'
      elif anum == 22:
        return 'Ti'
      elif anum == 23:
        return 'V'
      elif anum == 24:
        return 'Cr'
      elif anum == 25:
        return 'Mn'
      elif anum == 26:
        return 'Fe'
      elif anum == 27:
        return 'Co'
      elif anum == 28:
        return 'Ni'
      elif anum == 29:
        return 'Cu'
      elif anum == 30:
        return 'Zn'
      else:
        return 'nope'

    ###############################################################################################
    def bound_free_optical_depth(self,
                                 energy,
                                 column_densities
                                 ):
      # Assumes energy and column_densities are 1D Astropy quantities.
      which_ions = column_densities > 0
      ion_idx = np.flatnonzero(which_ions)

      # Convert units once, outside the numerical calculations.
      E = energy.to_value(u.eV)
      E_th = self.photo_E_th[ion_idx].to_value(u.eV)
      E_max = self.photo_E_max[ion_idx].to_value(u.eV)


      big_optical_depth = np.zeros((ion_idx.size, E.size), dtype=float)

      energy_mask = (
          (E[None, :] > E_th[:, None])
          & (E[None, :] < E_max[:, None])
      )

      # Indices of valid ion-energy pairs.
      i, j = np.nonzero(energy_mask)

      if i.size:
        E_0 = self.photo_E_0[ion_idx].to_value(u.eV)
        y_0 = np.asarray(self.photo_y_0[ion_idx])
        y_1 = np.asarray(self.photo_y_1[ion_idx])


        # These fit parameters are assumed dimensionless.
        y_w = np.asarray(self.photo_y_w[ion_idx])
        y_a = np.asarray(self.photo_y_a[ion_idx])
        p = np.asarray(self.photo_p[ion_idx])

        # Area × inverse area gives dimensionless optical depth.
        normalization = (
            self.photo_sig_0[ion_idx].to_value(u.cm**2)
            * column_densities[ion_idx].to_value(u.cm**-2)
        )

        # All calculations below operate on valid pairs only.
        x = E[j] / E_0[i] - y_0[i]
        y = np.sqrt(x * x + y_1[i]**2)

        aa = (x - 1.0)**2 + y_w[i]**2
        bb = (y + 1.0e-30)**(0.5 * (p[i] - 11.0))
        cc = (1.0 + np.sqrt(y / y_a[i]))**(-p[i])

        big_optical_depth[i, j] = normalization[i] * aa * bb * cc


      #which_ions = column_densities > 0
      #big_energy = np.broadcast_to(energy.to(u.eV).value, (np.sum(which_ions), energy.size)) * u.eV
      #energy_mask = (big_energy > self.photo_E_th[which_ions,None]) & (big_energy < self.photo_E_max[which_ions,None])

      #big_optical_depth = np.zeros(big_energy.shape)
      #if np.any(energy_mask):
      #    big_x  = np.zeros(big_energy.shape)
      #    big_y  = np.zeros(big_energy.shape)
      #    big_aa = np.zeros(big_energy.shape)
      #    big_bb = np.zeros(big_energy.shape)
      #    big_cc = np.zeros(big_energy.shape)

      #    big_x[energy_mask] = ((big_energy / self.photo_E_0[which_ions,None]) - self.photo_y_0[which_ions,None])[energy_mask]
      #    big_y[energy_mask] = (np.sqrt(big_x**2 + self.photo_y_w[which_ions,None]**2))[energy_mask]

      #    big_aa[energy_mask] = ((big_x-1)**2 + self.photo_y_w[which_ions,None]**2)[energy_mask]
      #    big_bb[energy_mask] = (np.power(big_y+1.0e-30, 0.5*(self.photo_p[which_ions,None]-11)))[energy_mask]
      #    big_cc[energy_mask] = (np.power(1 + np.sqrt(big_y / self.photo_y_a[which_ions,None]), self.photo_p[which_ions,None]))[energy_mask]

      #    big_cross_section = np.zeros(big_energy.shape)
      #    big_cross_section[energy_mask] = (self.photo_sig_0[which_ions,None] * big_aa * big_bb * big_cc)[energy_mask]

      #    big_optical_depth = (big_cross_section * column_densities[which_ions,None]).decompose().value

      return np.sum(big_optical_depth, axis=0)

    ###############################################################################################
    def cloudyelem(self,
                   anum
                   ):
      if anum == 1:
        return (  "hydrogen", "hydr")
      elif anum == 2:
        return (    "helium", "heli")
      elif anum == 3:
        return (   "lithium", "lith")
      elif anum == 4:
        return ( "beryilium", "bery")
      elif anum == 5:
        return (     "boron", "boro")
      elif anum == 6:
        return (    "carbon", "carb")
      elif anum == 7:
        return (  "nitrogen", "nitr")
      elif anum == 8:
        return (    "oxygen", "oxyg")
      elif anum == 9:
        return (  "fluorine", "fluo")
      elif anum == 10:
        return (      "neon", "neon")
      elif anum == 11:
        return (    "sodium", "sodi")
      elif anum == 12:
        return ( "magnesium", "magn")
      elif anum == 13:
        return (  "aluminum", "alum")
      elif anum == 14:
        return (   "silicon", "sili")
      elif anum == 15:
        return ("phosphorus", "phos")
      elif anum == 16:
        return (   "sulpher", "sulp")
      elif anum == 17:
        return (  "chlorine", "chlo")
      elif anum == 18:
        return (     "argon", "argo")
      elif anum == 19:
        return ( "potassium", "pota")
      elif anum == 20:
        return (   "calcium", "calc")
      elif anum == 21:
        return (  "scandium", "scan")
      elif anum == 22:
        return (  "titanium", "tita")
      elif anum == 23:
        return (  "vanadium", "vana")
      elif anum == 24:
        return (  "chromium", "chro")
      elif anum == 25:
        return ( "manganese", "mang")
      elif anum == 26:
        return (      "iron", "iron")
      elif anum == 27:
        return (    "cobalt", "coba")
      elif anum == 28:
        return (    "nickel", "nick")
      elif anum == 29:
        return (    "copper", "copp")
      elif anum == 30:
        return (      "zinc", "zinc")
      else:
        return (    "nuh-uh", "nope")

    ###############################################################################################
    def getspecies(self,
                   anum,
                   ion,
                   ntabs = 0
                   ):
        return np.extract((self.anum == anum) & (self.ion == ion), range(self.anum.size))

    ###############################################################################################
    def ionstr(self,
               inum
               ):
        if inum == 1:
            return 'I'
        elif inum == 2:
            return 'II'
        elif inum == 3:
            return 'III'
        elif inum == 4:
            return 'IV'
        elif inum == 5:
            return 'V'
        elif inum == 6:
            return 'VI'
        else:
            return 'nope'

###############################################################################################

