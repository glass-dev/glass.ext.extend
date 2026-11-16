
****************
glass.ext.extend
****************

This is a `GLASS`__ extension that extends an N-body lightcone simulation to
higher redshift.  New matter shells are drawn beyond the last simulated shell,
conditional on the shells before them, so that structure stays correlated
across the boundary.  With the shells extended to the last scattering surface,
the extension makes a full-sky CMB lensing convergence map.

The method is described in *Conditional random field sampling for
high-redshift extensions of lightcone simulations with application to CMB
lensing* (Fusari, Jeffrey & Joachimi, in prep).

__ https://glass.readthedocs.io


=================
Table of Contents
=================

.. toctree::
   :maxdepth: 2

   GLASS documentation <https://glass.readthedocs.io>
   usage
