from simtk.openmm.app import *
from simtk.openmm import *
from simtk.unit import *
from sys import stdout
import MDAnalysis as mda
import os

pdb = PDBFile('../../resources/alanine_dipeptide.pdb')
print(pdb.topology.getPeriodicBoxVectors())

pdb.topology.setPeriodicBoxVectors([[2, 0, 0], [0, 2, 0], [0, 0, 2]])
print(pdb.topology.getPeriodicBoxVectors())
print(dir(pdb.topology.setPeriodicBoxVectors))

forcefield = ForceField('amber99sb.xml')

integrator = LangevinIntegrator(300*kelvin, 1/picosecond, 0.002*picoseconds)
integrator.setRandomNumberSeed(1)

system = forcefield.createSystem(pdb.topology, nonbondedMethod=NoCutoff, constraints=AllBonds)
platform = Platform.getPlatformByName('CUDA') # we want to use CUDA
plugin_library = os.environ.get('MESA_OPENMM_PLUMED_LIBRARY')
if plugin_library:
    platform.loadPluginLibrary(plugin_library)
simulation = Simulation(pdb.topology, system, integrator, platform)
simulation.context.setPositions(pdb.positions)
simulation.minimizeEnergy()


simulation.reporters.append(PDBReporter('output_trial.pdb', 500))
simulation.reporters.append(DCDReporter('output_trial.dcd', 500))
simulation.reporters.append(StateDataReporter('output_trial.out', 500, step=True,
        potentialEnergy=True, temperature=True, speed=True))
simulation.step(400000)








