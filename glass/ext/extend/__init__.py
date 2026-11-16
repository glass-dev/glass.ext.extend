"""
glass.ext.extend: conditional sampling for the high-redshift extension of N-body lightcones.

Implements the method of "Conditional random field sampling for high-redshift
extensions of lightcone simulations with application to CMB lensing"
(Fusari, Jeffrey, Joachimi, in prep).

The production and validation drivers are base-suite-agnostic; suite-specific
knowledge lives in the loaders:
  glass.ext.extend.loaders.gowerstreet   Gower Street loader (shells, edges, HDF5-first
                                         cosmology with hard stops on missing parameters)
  glass.ext.extend.loaders.gowerstreet2  Gower Street 2 loader (same interface)
  glass.ext.extend.loaders.cosmogrid     CosmoGridV1 loader (same interface)
  glass.ext.extend.loaders.agora         Agora loader (same interface)
  glass.ext.extend.paths                 dispatches base-simulation resolution to the loaders
"""
