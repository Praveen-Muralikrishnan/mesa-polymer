from simtk.openmm import *
from simtk.openmm.app import *
from simtk.unit import *
from sys import stdout
import argparse
import os
import datetime

parser = argparse.ArgumentParser()
parser.add_argument('directory', type=str, help='directory to save output')
args = parser.parse_args()
os.makedirs(args.directory, exist_ok=True)

# gro = GromacsGroFile('conf/hydr-poly-26n-tip4p05-0arg-ua.gro')
# top = GromacsTopFile('topol/hydr-poly-26n-tip4p05-0arg-ua.top', periodicBoxVectors=gro.getPeriodicBoxVectors())
gro = GromacsGroFile('conf/polymer-tip3p-water.gro')
top = GromacsTopFile('topol/polymer-tip3p-topol.top', periodicBoxVectors=gro.getPeriodicBoxVectors())
# modeller = app.Modeller(top, gro)
# modeller.addExtraParticles()
system = top.createSystem(nonbondedMethod=PME, nonbondedCutoff=1*nanometer,
        constraints=HBonds)
        
# integrator = NoseHooverIntegrator(0.002*picoseconds)
temperature = 300*kelvin
friction = 1/picosecond
step_size = 2*femtoseconds
integrator = LangevinIntegrator(temperature, friction, step_size)
# polymer_atoms = list(range(0,25))


# adding barostat
pressure = 1*atmospheres
system.addForce(MonteCarloBarostat(pressure, temperature))

# system_atoms = [atom.index for atom in top.topology.atoms() if atom.name != 'MW']

# print(system_atoms)

# integrator.addSubsystemThermostat(system_atoms,
#                                   thermostatedPairs=[],
#                                   temperature=300,
#                                   relativeTemperature=300,
#                                   collisionFrequency=0.2/picoseconds,
#                                   relativeCollisionFrequency=0.2/picoseconds)
# # print(water_OW)
# # integrator.addSubsystemThermostat(polymer_atoms, thermostatedPairs=[], temperature=300, relativeTemperature=300, collisionFrequency=0.2/picoseconds, relativeCollisionFrequency=0.2/picoseconds)
# # Adding thermostat for water molecules
# # water_OW = [atom.index for atom in top.topology.atoms() if atom.residue.name == 'water']

platform=Platform.getPlatformByName('CUDA')

simulation = Simulation(top.topology, system, integrator,platform)
simulation.context.setPositions(gro.positions)
# print("Initial positions:", gro.positions)  # Debugging print

initial_energy = simulation.context.getState(getEnergy=True).getPotentialEnergy()
print("Initial potential energy:", initial_energy)  # Debugging print


# print("Starting energy minimization")
simulation.minimizeEnergy()
simulation.context.setVelocitiesToTemperature(300*kelvin)
simulation.context.computeVirtualSites()
# print('Minimizing energy...')
# nsteps = 100  # Number of minimization steps
# for step in range(nsteps):
#     simulation.step(1)  # Perform a single step of minimization
#     state = simulation.context.getState(getEnergy=True)
#     potential_energy = state.getPotentialEnergy()
#     print(f"Step {step + 1}/{nsteps} - Potential Energy: {potential_energy}")


print("Energy minimization done.")
# outfile = os.path.join(os.cwd(), 'output_nomass.txt')
# pdbfile = os.path.join(os.cwd(), 'output_nomass.pdb')
# simulation.reporters.append(PDBReporter(pdbfile, 10000))
# simulation.reporters.append(StateDataReporter(outfile, 10000, step=True,
#         potentialEnergy=True, kineticEnergy=True, totalEnergy=True, temperature=True, volume=True))
print("Starting equilibration")
print(datetime.datetime.now())
simulation.step(50000) #0.1 ns equilibration at a 2 fs time step
print("Ending equilibration")
print(datetime.datetime.now())
print("equilibration done.")

simulation.currentStep = 0
outfile = os.path.join(args.directory, 'output_nomass.txt')
pdbfile = os.path.join(args.directory, 'output_nomass.pdb')
simulation.reporters.append(PDBReporter(pdbfile, 10000))
simulation.reporters.append(StateDataReporter(outfile, 10000, step=True,
        potentialEnergy=True, kineticEnergy=True, totalEnergy=True, temperature=True, volume=True))
simulation.step(5000000) #10ns production
print("production done")