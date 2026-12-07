from openmm.app import *
from openmm import *
from openmm.unit import *
from sys import stdout
from src.molecule_spec_sutils import Sutils
import argparse
import os
import MDAnalysis as mda

for i in range(1,4):
    Sutils.remove_water_mol_and_Cl_from_pdb_file(
            folder_for_pdb = f'run_{i}',
            preserve_original_file = True)
