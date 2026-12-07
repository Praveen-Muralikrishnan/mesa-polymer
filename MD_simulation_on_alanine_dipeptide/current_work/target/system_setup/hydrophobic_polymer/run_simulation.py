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

gro = GromacsGroFile('conf/hydr-poly-26n-tip4p05-0arg-vac-ua.gro')
top = GromacsTopFile('topol/hydr-poly-26n-tip4p05-0arg-vac-ua.top', periodicBoxVectors=gro.getPeriodicBoxVectors())
system = top.createSystem(nonbondedMethod=PME, nonbondedCutoff=1*nanometer,
        constraints=HBonds)
        
integrator = NoseHooverIntegrator(0.002*picoseconds)
polymer_atoms = list(range(0,26))

integrator.addSubsystemThermostat(polymer_atoms, thermostatedPairs=[], temperature=300, relativeTemperature=300, collisionFrequency=0.2/picoseconds, relativeCollisionFrequency=0.2/picoseconds)

platform=Platform.getPlatformByName('CUDA')

simulation = Simulation(top.topology, system, integrator,platform)
simulation.context.setPositions(gro.positions)


#outfile = os.path.join(args.directory, 'output_nomass.txt')
#pdbfile = os.path.join(args.directory, 'output_nomass.pdb')
#simulation.reporters.append(PDBReporter(pdbfile, 100))
#simulation.reporters.append(StateDataReporter(outfile, 100, step=True,
#        potentialEnergy=True, kineticEnergy=True, totalEnergy=True, temperature=True, volume=True))
print("Starting energy minimization")
simulation.minimizeEnergy()
simulation.context.setVelocitiesToTemperature(300*kelvin)
print("Energy minimization done.")
print("Starting equilibration")
print(datetime.datetime.now())
simulation.step(500000) #1ns equilibration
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

