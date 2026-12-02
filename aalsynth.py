# TBD List:
# "clean up" means to standardize the coding format (e.g., function definitions),
#                                 parameter names (e.g., with underscores),
#                  to remove commented and unused code
# "test imports" means to determine if each of the imported packages needs to be there
# General  -- AALSynth documentation and user guide
#          -- RL NV COS paper
# aalsynth -- Add wind modelling
# AbsCloud -- Clean up, test imports
# atomic   -- Clean up, test imports
# cloudy   -- Clean up, test imports
# corona   -- Placement of corona tuned to UV/X-ray photometric data?
# doppler  -- Clean up, test imports
# hstqso   -- Clean up, test imports
#          -- Fix datapath
# mcgv     -- Get steady-state velocity field
#          -- Doppler shift of shield cells
# ntdisk   -- Clean up, test imports
#          -- Slim disk, ADAF models                          #FUTURE
#          -- MAD models                                      #FUTURE
# quasar   -- Clean up, test imports
#          -- Incorporate emission lines into integration of absorbed flux
#          -- Fitting routine -- parameter uncertainties
#                             -- potential for fixed parameters  #FUTURE

# Added by UM-Flint CIT on 2026-11-24: Python 3.14 and later start multiprocessing workers with
# "forkserver" by default, which re-runs this script in every worker (it has no
# `if __name__ == "__main__":` guard) and crashes. "fork" is what Python 3.13 and older used;
# the workers share the parent's memory as before.
import multiprocessing
multiprocessing.set_start_method("fork")

import numpy       as np
import interactive as ia
import sys
import time        as tm

from astropy  import constants as const
from astropy  import units     as u
from quasar   import Quasar
from readpars import readpars

#######################################################################################
breakstr = "#" * 50

inputfile = "AALSynth_input.txt"

if len(sys.argv) > 1:
  inputfile = sys.argv[1]

print(breakstr)
print(breakstr)
print("Welcome to AALSynth. Your one-stop-shop for modelling associated absorbers.")
print(breakstr)

######################################################
mypars = readpars(inputfile)
######################################################
ntabs = 0
print(breakstr)
if __name__ == '__main__':
  myquasar = Quasar(mypars)

  ######################################################
  print(breakstr)
  myquasar.initialize_disk()
  print("\t" * (ntabs + 1) + "Calculating disk")
  myquasar.mydisk.makedisk(ntabs = ntabs + 1)
  print("\t" * (ntabs + 1) + "Determining disk photosphere")
  myquasar.mydisk.photosphere(ntabs = ntabs + 1)

  ######################################################
  print(breakstr)
  myquasar.initialize_corona()
  myquasar.mycorona.activate_lamppost(ntabs = ntabs + 1)

  ######################################################
  print(breakstr)
  if mypars.calcwind:
    myquasar.initialize_wind()

    print("\t"*(ntabs + 1) + "Picking out potential cells that need to be force-multiplied...")
    Mtot_mag_grid = np.sqrt(myquasar.mywind.MRgrid*myquasar.mywind.MRgrid + myquasar.mywind.MZgrid*myquasar.mywind.MZgrid)
    try:
      number_density = myquasar.mywind.ref_number_density * np.exp(myquasar.mywind.ln_number_density)
      tau_es = (number_density * const.sigma_T.cgs * myquasar.mywind.DRR * myquasar.mydisk.rg).decompose()
      print("\t"*(ntabs + 2) + f"Electron scattering optical depth range: {np.min(tau_es)} to {np.max(tau_es)}")

      which_cells = myquasar.mywind.boundary_mask
      print("\t"*(ntabs + 2) + f"cells with boundary mask: {np.sum(which_cells)}")
      if np.sum(which_cells) > 0:
        which_cells = myquasar.mywind.boundary_mask & (Mtot_mag_grid == 0)
        print("\t"*(ntabs + 2) + f"cells with boundary mask + M=0: {np.sum(which_cells)}")
        if np.sum(which_cells) > 0:
          which_cells = myquasar.mywind.boundary_mask & (Mtot_mag_grid == 0)  & (number_density.to(u.cm**-3).value >= 9.0e-6)
          print("\t"*(ntabs + 2) + f"cells with boundary mask + M=0 + 9.0e-6 < n[cm-3]: {np.sum(which_cells)}")
          if np.sum(which_cells) > 0:
            which_cells = myquasar.mywind.boundary_mask & (Mtot_mag_grid == 0)  & (number_density.to(u.cm**-3).value >= 9.0e-6) & \
              (number_density.to(u.cm**-3).value < 1.0e+15)
            print("\t"*(ntabs + 2) + f"cells with boundary mask + M=0 + 9.0e-6 < n[cm-3] < 1.0e+15: {np.sum(which_cells)}")
            if np.sum(which_cells) > 0 and np.min(tau_es) < 0.7:
              which_cells = myquasar.mywind.boundary_mask & (Mtot_mag_grid == 0)  & (number_density.to(u.cm**-3).value >= 9.0e-6) & \
                (number_density.to(u.cm**-3).value < 1.0e+15) & (tau_es < 0.7)
              print("\t"*(ntabs + 2) + f"cells with boundary mask + M=0 + 9.0e-6 < n[cm-3] < 1.0e+15 + tau_es < 0.7: {np.sum(which_cells)}")

    except:
      print(f"tau_es = {myquasar.mywind.ref_number_density * np.exp(myquasar.mywind.ln_number_density)} * {const.sigma_T.cgs} * {myquasar.mywind.DRR * myquasar.mydisk.rg}")
      input("pause")

    if np.sum(which_cells) > 0:
      print("\t" * (ntabs + 2) + f"Calculating force multipliers for {np.sum(which_cells)} cells")
      myquasar._wnd_force_multiplier_cylindrical(which_cells,
                                                 ntabs = ntabs + 3
                                                )
      Mtot_mag_grid = np.sqrt(myquasar.mywind.MRgrid*myquasar.mywind.MRgrid + myquasar.mywind.MZgrid*myquasar.mywind.MZgrid)
      which_cells2 = myquasar.mywind.boundary_mask & (Mtot_mag_grid == 0)
      print("\t" * ntabs + f"Setting force multipliers to unity in the radial direction for {np.sum(which_cells2)} cells")
      myquasar.mywind.MRgrid[which_cells2] = myquasar.mywind.RR[which_cells2] / np.sqrt(myquasar.mywind.RR[which_cells2]**2 + myquasar.mywind.ZZ[which_cells2]**2)
      myquasar.mywind.MZgrid[which_cells2] = myquasar.mywind.ZZ[which_cells2] / np.sqrt(myquasar.mywind.RR[which_cells2]**2 + myquasar.mywind.ZZ[which_cells2]**2)
    else:
      print("I ain't got no cells in the boundary to evolve!")

    t0 = tm.time() * u.s
    done = False
    while not done:
      # Want to pack the density and velocity components into a vector to be input into scipy's least_squares routine
      # The function to be fit will be the residuals
      old_number_density = myquasar.mywind.ref_number_density * np.exp(myquasar.mywind.ln_number_density)

      res = myquasar._wnd_solve_euler_cylindrical(plotstream = True,
                                                  ntabs = ntabs + 1
                                                )

      if res.success:
        myquasar.mywind.ln_number_density, myquasar.mywind.u = myquasar.mywind._EULER_unpack_vector(res.x)
        myquasar.mywind.plot_grid(myquasar.mywind.boundary_mask,
                                  plotstream = True,
                                  ntabs = ntabs + 1
                                )

        new_number_density = myquasar.mywind.ref_number_density * np.exp(myquasar.mywind.ln_number_density)
        fm_update_mask = np.fabs(new_number_density / (old_number_density + sys.float_info.epsilon) - 1) > 0.1
        if np.any(fm_update_mask):
          print("\t" * (ntabs + 1) + f"Calculating force multipliers for {np.sum(fm_update_mask)} cells")
          myquasar._wnd_force_multiplier_cylindrical(fm_update_mask,
                                                    ntabs = ntabs + 2
                                                    )
        else:
          done = True

      else:
        print("\t" * ntabs + "scipy.optimize.least_squares failed")
        print("\t" * ntabs + f"{res.message}")
        done = True

      if done or (tm.time() * u.s - t0 > 300. * u.s):
          myquasar.mywind.write_wind()
          t0 = tm.time() * u.s

    #  .
    #  .
    #  .

  ######################################################
  print(breakstr)
  if mypars.calcabscl:
    myquasar.initialize_clouds()

######################################################
print(breakstr)
myquasar.readspec()
myquasar._build_modwave(wres = mypars.vres * np.average(myquasar.mydata.new_w) / const.c.to(u.km/u.s))
######################################################
print(breakstr)
if mypars.interactive:
  dummy_show_geometry = mypars.showgeometry
  mypars.showgeometry = True
  myquasar = ia.interactive_main(myquasar)
  mypars.showgeometry = dummy_show_geometry
elif mypars.calcabscl:
  print(breakstr)

  myquasar.clouds = myquasar.fitabs()
  
  myquasar.printpars()
  myquasar._abs_write_clouds(myquasar.clouds)
