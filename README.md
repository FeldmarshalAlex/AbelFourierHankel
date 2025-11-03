# AbelFourierHankel
Novel computational framework for reconstructing radial dielectric permittivity profiles from interferometric phase data using the Fourier-Abel-Hankel transform cycle. 


Should be used in a similar way to restore the permittivity "epsilon_r" and estimate the error of the result "rmsd":

method = Abel.Inverse_problem(symmetrize_distribution(phase), phase, len(phase), dy*len(phase),
                              lambd=lambd, n_en=1, debug=False)
epsilon_r, rmsd = method.main()

where dy is the grid step in cm, phase is phase slice, lambd is the wavelength in cm, n_en is the refractive index of the medium. 

