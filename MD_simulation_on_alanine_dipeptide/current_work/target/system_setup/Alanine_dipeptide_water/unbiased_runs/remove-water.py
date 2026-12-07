from openmm.app import *
from openmm import *
from openmm.unit import *
from sys import stdout
from src.molecule_spec_sutils import Sutils
import argparse
import os
import MDAnalysis as mda

Sutils.remove_water_mol_and_Cl_from_pdb_file(
        config_file = 'config_trp_cage.py',
        folder_for_pdb = f'unbiased_runs',
        preserve_original_file = True)
