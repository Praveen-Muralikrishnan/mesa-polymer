from simtk.openmm import *
from simtk.openmm.app import *
from simtk.unit import *
from sys import stdout
import argparse
import os
from src.molecule_spec_sutils import Sutils, Alanine_dipeptide_on_graphene

parser = argparse.ArgumentParser()
parser.add_argument('directory',
        type=str, help='directory to save output')
args = parser.parse_args()
os.makedirs(args.directory, exist_ok=True)

gro = GromacsGroFile(file='solv_ala_dip_neutral.gro')
top = GromacsTopFile(file='topol.top',
                     periodicBoxVectors=gro.getPeriodicBoxVectors(),
                     includeDir='charmm36-jul2017.ff/',
                     defines={'DPOSRES':True})
system = top.createSystem(nonbondedMethod=PME,
                          nonbondedCutoff=1*nanometer,
                          constraints=HBonds)

integrator = NoseHooverIntegrator(0.002*picoseconds)
peptide_atoms = list(range(0,22))
water = list(range(22, 1522))

integrator.addSubsystemThermostat(peptide_atoms,
                                  thermostatedPairs=[],
                                  temperature=300,
                                  relativeTemperature=300,
                                  collisionFrequency=0.2/picoseconds,
                                  relativeCollisionFrequency=0.2/picoseconds)

integrator.addSubsystemThermostat(water,
                                  thermostatedPairs=[],
                                  temperature=300,
                                  relativeTemperature=300,
                                  collisionFrequency=1/picoseconds,
                                  relativeCollisionFrequency=1/picoseconds)

platform=Platform.getPlatformByName('CUDA')

simulation = Simulation(top.topology, system, integrator,platform)
simulation.context.setPositions(gro.positions)
print('created system')

print('minimizing energy')
simulation.minimizeEnergy()
simulation.context.setVelocitiesToTemperature(300*kelvin)
print('starting equilibration')
simulation.step(500000) #1ns equilibration
print("equilibration done.")
simulation.currentStep = 0
outfile = os.path.join(args.directory, 'output.txt')
pdbfile = os.path.join(args.directory, 'output.pdb')
simulation.reporters.append(PDBReporter(pdbfile, 10000))
simulation.reporters.append(StateDataReporter(file=outfile,
                                              reportInterval=10000,
                                              step=True,
                                              potentialEnergy=True, 
                                              kineticEnergy=True, 
                                              totalEnergy=True, 
                                              temperature=True,
                                              volume=True))
simulation.step(500000) #2ns production

## remove water from the files 
#for i in range(1,4):
#    os.makedirs(f'run_zcut_charmm_20_{i}', exist_ok=True)
#    Sutils.remove_water_mol_and_Cl_from_pdb_file(
#            folder_for_pdb=f'run_zcut_charmm_20_{i}',
#            preserve_original_file=True)
#

