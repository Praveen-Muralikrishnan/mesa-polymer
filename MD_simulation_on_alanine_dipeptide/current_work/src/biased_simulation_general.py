import os
import datetime
import re
import numpy as np
from math import sqrt
import subprocess
import argparse
import sys 
import MDAnalysis as mda
from MDAnalysis import transformations
import importlib

from src.molecule_spec_sutils import (
        Sutils,
        Trp_cage,
        Alanine_dipeptide,
        Trp_cage_graphene,
        Alanine_dipeptide_on_graphene,
        Lk_alpha_14,
        Lk_alpha_14_on_silica,
        Hydrophobic_polymer)
from src.ANN_simulation import (
        Helper_func,
        single_biased_simulation_data)
from src.autoencoders import autoencoder
from openmm.openmm import CustomExternalForce
from simtk.openmm.app import (
        PDBFile,
        GromacsGroFile,
        GromacsTopFile,
        Modeller, 
        ForceField,
        Simulation,
        PDBReporter, 
        DCDReporter,
        StateDataReporter, 
        PME, 
        HBonds, 
        NoCutoff,
        CutoffNonPeriodic)
from simtk.openmm import (
        Vec3,
        VerletIntegrator,
        Platform,
        AndersenThermostat,
        MonteCarloBarostat,
        LangevinIntegrator,
        NoseHooverIntegrator)
from simtk.unit import (
        kelvin,
        picosecond,
        picoseconds,
        nanometers,
        molar,
        atmospheres)
import ast

# suppress some MDAnalysis warnings about PSF files
#import warnings
#warnings.filterwarnings('ignore')

############################ PARAMETERS BEGIN ###############################################################

parser = argparse.ArgumentParser()
parser.add_argument("molecule", type=str,
        help="type of molecule for the simulation")
parser.add_argument("record_interval", type=int,
        help="interval to take snapshots")
parser.add_argument("total_num_of_steps", type=int,
        help="total number of simulation steps")
parser.add_argument("force_constant", type=float,
        help="force constants")
parser.add_argument("folder_to_store_output_files", type=str,
        help="folder to store the output pdb and report files")
parser.add_argument("autoencoder_info_file", type=str,
        help="file to store autoencoder information (coefficients)")
parser.add_argument("pc_potential_center", type=str,
        help="potential center (should include 'pc_' as prefix)")
parser.add_argument("whether_to_add_water_mol_opt", type=str,
        help='whether to add water (options: explicit, implicit, water_already_included, no_water)')
parser.add_argument("ensemble_type", type=str,
        help='simulation ensemble type, either NVT or NPT')
parser.add_argument("--out_traj", type=str, default=None,
        help="output trajectory file")
parser.add_argument("--layer_types", type=str,
        help='layer types')
parser.add_argument("--num_of_nodes", type=str,
        help='number of nodes in each layer')
parser.add_argument("--scaling_factor", type=float,
        help='scaling_factor for ANN_Force')
parser.add_argument("--temperature", type=int, default=300,
        help='simulation temperature')
parser.add_argument("--starting_pdb_file", type=str, default='auto',
        help='the input pdb file to start simulation')
parser.add_argument("--starting_frame", type=int, default=0,
                    help="index of starting frame in the starting pdb file")
parser.add_argument("--minimize_energy", type=int, default=1,
                    help='whether to minimize energy (1 = yes, 0 = no)')
parser.add_argument("--data_type_in_input_layer", type=int, default=1,
                    help='data_type_in_input_layer, 0 = cos/sin, 1 = Cartesian coordinates')
parser.add_argument("--platform", type=str,
                    help='platform on which the simulation is run')
parser.add_argument("--device", type=str, default='none',
                    help='device index to run simulation on')
parser.add_argument("--checkpoint", type=int, default=1,
                    help="whether to save checkpoint at the end of the simulation")
parser.add_argument("--starting_checkpoint", type=str, default="auto",
                    help='starting checkpoint file, to resume simulation ("none" means no starting checkpoint file is provided, "auto" means automatically)')
parser.add_argument("--equilibration_steps", type=int, default=1000,
                    help="number of steps for the equilibration process")
parser.add_argument("--fast_equilibration", type=int, default=0,
                    help="do fast equilibration by running biased simulation with larger force constant")
parser.add_argument("--remove_eq_file", type=int, default=1,
                    help="remove equilibration pdb files associated with fast equilibration")
parser.add_argument("--auto_equilibration",
                    help="enable auto equilibration so that it will run enough equilibration steps", action="store_true")
# next few options are for metadynamics
parser.add_argument("--bias_method", type=str, default='US',
                    help="biasing method for enhanced sampling, US = umbrella sampling, MTD = metadynamics")
parser.add_argument("--MTD_pace", type=int,
                    help="pace of metadynamics")
parser.add_argument("--MTD_height", type=float,
                    help="height of metadynamics")
parser.add_argument("--MTD_sigma", type=float)
parser.add_argument("--MTD_WT", type=int,
                    help="whether to use well-tempered version")
parser.add_argument("--MTD_biasfactor", type=float,
                    help="biasfactor of well-tempered metadynamics")
# following is for plumed script
parser.add_argument("--plumed_file", type=str, default=None,
                    help="plumed script for biasing force, used only when the bias_method == plumed_other")
parser.add_argument("--plumed_add_string", type=str, default="",
                    help="additional string to be attached to the end of plumed script in args.plumed_file")
# note on "force_constant_adjustable" mode:
# the simulation will stop if either:
# force constant is greater or equal to max_force_constant
# or distance between center of data cloud and potential center is smaller than distance_tolerance
parser.add_argument(
    "--fc_adjustable", help="set the force constant to be adjustable", action="store_true")
parser.add_argument("--max_fc", type=float,
                    help="max force constant (for force_constant_adjustable mode)")
parser.add_argument("--fc_step", type=float,
                    help="the value by which the force constant is increased each time (for force_constant_adjustable mode)")
parser.add_argument("--distance_tolerance", type=float,
                    help="max distance allowed between center of data cloud and potential center (for force_constant_adjustable mode)")
parser.add_argument("--autoencoder_file",
        type=str,
        help="pkl file that stores autoencoder (for force_constant_adjustable mode)")
parser.add_argument("--remove_previous",
        help="remove previous outputs while adjusting force constants",
        action="store_true")
parser.add_argument("--config_file",
        help="")

args = parser.parse_args()

print("starting the biased simulation at %s" %
      datetime.datetime.now())  # to calculate compile time

config_module=importlib.import_module(args.config_file)

assert config_module is not None, "Please provide a value for config module"


config_vars_defaults={"layer_types":config_module.CONFIG_27,
            "num_of_nodes":str(config_module.CONFIG_3[:3]),
            "scaling_factor":config_module.CONFIG_49,
            "platform":config_module.CONFIG_23,
            "MTD_pace": config_module.CONFIG_66,
            "MTD_height":config_module.CONFIG_67,
            "MTD_sigma":config_module.CONFIG_68,
            "MTD_WT":config_module.CONFIG_69,
            "MTD_biasfactor":config_module.CONFIG_70,
            "max_fc":config_module.CONFIG_32,
            "fc_step":config_module.CONFIG_34,
            "distance_tolerance":config_module.CONFIG_35
            }

# Update the default values of the corresponding arguments
for arg_name, default_value in config_vars_defaults.items():
    parser.set_defaults(**{arg_name: default_value})

args = parser.parse_args()

record_interval = args.record_interval
total_number_of_steps = args.total_num_of_steps
force_constant = args.force_constant
scaling_factor = args.scaling_factor
num_of_nodes = re.sub("\[|\]|\"|\'| ", '', args.num_of_nodes).split(',')
num_of_nodes = [int(item) for item in num_of_nodes]
out_format = '.pdb'

temperature = args.temperature
input_data_type = ['cossin', 'Cartesian',
                   'pairwise'][args.data_type_in_input_layer]

# this is used to separate outputs for different networks into different folders
folder_to_store_output_files = args.folder_to_store_output_files
autoencoder_info_file = args.autoencoder_info_file

# this API is the generalization for higher-dimensional cases
potential_center = list([float(x) for x in args.pc_potential_center.replace('"', '')
                         .replace('pc_', '').split(',')])  

def run_simulation(force_constant, number_of_simulation_steps):
    if not os.path.exists(folder_to_store_output_files):
        try:
            os.makedirs(folder_to_store_output_files)
        except:
            pass
    assert(os.path.exists(folder_to_store_output_files))
    force_field_file = {
            'Alanine_dipeptide': 'amber99sb.xml',
            'Trp_cage': 'amber99sb.xml',
            '2src': 'amber03.xml',
            '1y57': 'amber03.xml',
            'BetaHairpin': 'amber03.xml',
            'C24': 'charmm36.xml',
            'BPTI': 'amber03.xml',
            'Trp_cage_graphene': '../target/system_setup/Trp_cage_graphene/amber99sb-ildn.ff/amber99sb.xml',
            }[args.molecule]
    water_field_file = {
            'Alanine_dipeptide': 'tip3p.xml',
            'Trp_cage': 'tip3p.xml',
            '2src': 'tip3p.xml',
            '1y57': 'tip3p.xml',
            'BetaHairpin': 'tip3p.xml',
            'C24': 'charmm36/spce.xml',
            'BPTI': 'tip4pew.xml',
            'Trp_cage_graphene': 'tip3p.xml'}[args.molecule]
    
    water_model = water_field_file.replace('.xml', '').replace('charmm36/', '')
    ionic_strength = {
            'Alanine_dipeptide': 0 * molar,
            'Trp_cage': 0 * molar,
            '2src': 0.5 * .15 * molar,
            '1y57': 0.5 * .15 * molar,
            'BetaHairpin': 0 * molar,
            'C24': 0 * molar,
            'BPTI': 0 * molar,
            'Trp_cage_graphene': 0 * molar}[args.molecule]
    implicit_solvent_force_field = 'amber03_obc.xml'

    pdb_reporter_file = '%s/output_fc_%s_pc_%s_T_%d_%s_%s.pdb' % (
            folder_to_store_output_files,
            force_constant,
            str(potential_center).replace(' ', ''),
            temperature,
            args.whether_to_add_water_mol_opt,
            args.ensemble_type)

    if args.starting_pdb_file == 'auto':
        input_pdb_file_of_molecule = {
                                      'Alanine_dipeptide': '../resources/alanine_dipeptide.pdb',
                                      'Trp_cage': '../resources/solvated_trp_cage.pdb',
                                      '2src': '../resources/2src.pdb',
                                      '1y57': '../resources/1y57.pdb',
                                      'BetaHairpin': '../resources/BetaHairpin.pdb',
                                      'C24': '../resources/C24.pdb', 
                                      'BPTI': '../resources/bpti.pdb',
                                      'Trp_cage_graphene': ''}[args.molecule]
    else:
        input_pdb_file_of_molecule = args.starting_pdb_file
        pdb_reporter_file = pdb_reporter_file.split('.pdb')[0] + '_sf_%s.pdb' % \
            args.starting_pdb_file.split('_sf_')[0].split('.pdb')[0].split('/')[-1]   # 'sf' means 'starting_from'

    print("start_pdb = %s" % input_pdb_file_of_molecule)
    if args.starting_frame != 0:
        pdb_reporter_file = pdb_reporter_file.split(
            '.pdb')[0] + '_ff_%d.pdb' % args.starting_frame   # 'ff' means 'from_frame'
     
    # override pdb_report_file with the file name provided in argument (if it is not None)
    if not args.out_traj is None:
        pdb_reporter_file = args.out_traj

    state_data_reporter_file = pdb_reporter_file.replace('output_fc',
            'report_fc').replace('.pdb', '.txt')
    checkpoint_file = pdb_reporter_file.replace('output_fc',
            'checkpoint_fc').replace('.pdb', '.chk')
    
    if args.fast_equilibration:
        checkpoint_file = checkpoint_file.replace(str(force_constant), 
                str(args.force_constant))

    # check existence
    for item_filename in [pdb_reporter_file, state_data_reporter_file]:
        Helper_func.backup_rename_file_if_exists(item_filename)

    flag_random_seed = 0  # whether we need to fix this random seed
    box_size = {
                'Alanine_dipeptide':2.0,
                'Trp_cage': 4.5, 
                '2src': 8.0, 
                '1y57': 8.0,
                'BetaHairpin': 5,
                'C24': 5, 
                'BPTI': 5.1263}[args.molecule]
    
    time_step = config_module.CONFIG_22       # simulation time step, in ps

    index_of_backbone_atoms=config_module.get_mol_param(config_module.CONFIG_57,molecule_name=config_module.CONFIG_30)
    
    layer_types = config_module.CONFIG_27
    simulation_constraints = HBonds

    pdb = PDBFile(input_pdb_file_of_molecule)
    modeller = Modeller(pdb.topology, pdb.getPositions(frame=args.starting_frame))

    #print(f"Number of water molecules to be added:{num_of_water_and_ions_to_add}")
    #Finding the box dimensions
    with open(input_pdb_file_of_molecule,"r") as file:
        cryst1_line=[line for line in file if line.startswith('CRYST1')]
        try:
            box_x,box_y,box_z=[float(x) for x in cryst1_line[0].split()[1:4]]
        except IndexError:
            print(f"No unit dimensions found in {input_pdb_file_of_molecule}. Using default dimensions: {box_size}")
            box_x,box_y,box_z=box_size,box_size,box_size
        print(f"Unit cell dimensions: {box_x},{box_y},{box_z} Angstroms")

    
    if args.whether_to_add_water_mol_opt == 'explicit':
        forcefield = ForceField(force_field_file, water_field_file)
        #Finding the number of water molecules to add
        u=mda.Universe(input_pdb_file_of_molecule)
        num_of_water_and_ions_to_add=len(u.select_atoms("resname HOH or element Na Cl").residues)
    
        modeller.addSolvent(
                forcefield, 
                model=water_model, 
                boxSize=Vec3(box_x/10.0,box_y/10.0,box_z/10.0)*nanometers,
                numAdded=num_of_water_and_ions_to_add,
                neutralize=True)
        #modeller.addHydrogens(forcefield)
        # need to fix the following line
        #modeller.addSolvent(forcefield, model=water_model, numAdded=,
                            #ionicStrength=ionic_strength)
        if not water_model == 'spce':
            modeller.addExtraParticles(forcefield)
        system = forcefield.createSystem(
                modeller.topology,
                nonbondedMethod=PME,
                nonbondedCutoff=1.0 * nanometers,
                constraints=simulation_constraints,
                ewaldErrorTolerance=0.0005)
    elif args.whether_to_add_water_mol_opt == 'implicit':
        forcefield = ForceField(force_field_file, implicit_solvent_force_field)
        modeller.addHydrogens(forcefield)
        modeller.addExtraParticles(forcefield)
        system = forcefield.createSystem(
                pdb.topology,
                nonbondedMethod=CutoffNonPeriodic, 
                nonbondedCutoff=5 * nanometers,
                constraints=simulation_constraints,
                rigidWater=True,
                removeCMMotion=True)
    elif args.whether_to_add_water_mol_opt == 'no_water':
        forcefield = ForceField(force_field_file, water_field_file)
        modeller.addExtraParticles(forcefield)
        modeller.addHydrogens(forcefield)
        system = forcefield.createSystem(
                modeller.topology, 
                nonbondedMethod=NoCutoff,
                nonbondedCutoff=1.0 * nanometers,
                constraints=simulation_constraints)
        box_vectors=np.diag([box_x*nanometers,box_y*nanometers,box_z*nanometers])
        system.setDefaultPeriodicBoxVectors(*box_vectors)
                #boxSize=Vec3(box_x/10.0,box_y/10.0,box_z/10.0)*nanometers)
    elif args.whether_to_add_water_mol_opt == 'water_already_included':
        forcefield = ForceField(force_field_file, water_field_file)
        modeller.addExtraParticles(forcefield)
        modeller.addHydrogens(forcefield)
        system = forcefield.createSystem(
                modeller.topology,
                nonbondedMethod=PME,
                nonbondedCutoff=1.0 * nanometers,
                constraints=simulation_constraints)
    else:
        raise Exception("parameter error")

    # print modeller.topology.getPeriodicBoxVectors()

    system.addForce(AndersenThermostat(temperature*kelvin, 1/picosecond))
    if args.ensemble_type == "NPT" and args.whether_to_add_water_mol_opt == 'explicit':
        system.addForce(MonteCarloBarostat(1*atmospheres, temperature*kelvin, 25))

    # add custom force (only for biased simulation)
    if args.bias_method == "US":
        if float(force_constant) != 0:
            from ANN import ANN_Force
            force = ANN_Force()
            force.set_layer_types(layer_types)
            force.set_data_type_in_input_layer(args.data_type_in_input_layer)
            force.set_list_of_index_of_atoms_forming_dihedrals_from_index_of_backbone_atoms(
                index_of_backbone_atoms)
            force.set_index_of_backbone_atoms(index_of_backbone_atoms)
            if args.data_type_in_input_layer == 2:
                force.set_list_of_pair_index_for_distances(config_module.CONFIG_80)
            force.set_num_of_nodes(num_of_nodes)
            force.set_potential_center(potential_center)
            force.set_force_constant(float(force_constant))
            unit_scaling = 1.0  # TODO: check unit scaling
            # since default unit is nm in OpenMM
            force.set_scaling_factor(float(scaling_factor) / unit_scaling)

            temp_coeffs, temp_bias = np.load(
                autoencoder_info_file, allow_pickle=True)

            # TODO: need to fix following for multi-hidden layer cases
            # temp_coeffs = [ast.literal_eval(content[0].strip())[
            #     0], ast.literal_eval(content[1].strip())[0]]
            # temp_bias = [ast.literal_eval(content[2].strip())[
            #     0], ast.literal_eval(content[3].strip())[0]]
            for item_layer_index in [0, 1]:
                assert (len(temp_coeffs[item_layer_index]) ==
                        num_of_nodes[item_layer_index] * num_of_nodes[item_layer_index + 1]), \
                    (len(temp_coeffs[item_layer_index]),
                     num_of_nodes[item_layer_index], num_of_nodes[item_layer_index + 1])
                assert (len(temp_bias[item_layer_index]) == num_of_nodes[item_layer_index + 1]), (len(
                    temp_bias[item_layer_index]), num_of_nodes[item_layer_index + 1])

            force.set_coeffients_of_connections(
                [item_w.tolist() for item_w in temp_coeffs])
            force.set_values_of_biased_nodes(
                [item_w.tolist() for item_w in temp_bias])

            system.addForce(force)
    elif args.bias_method == "MTD":
        from openmmplumed import PlumedForce
        molecule_type = {
                        'Alanine_dipeptide':Alanine_dipeptide,
                        'Trp_cage': Trp_cage, 
                        '2src': Src_kinase,
                        '1y57': Src_kinase, 
                        'BetaHairpin': BetaHairpin}[args.molecule]
        plumed_force_string = molecule_type.get_expression_script_for_plumed()
        with open(autoencoder_info_file, 'r') as f_in:
            plumed_force_string += f_in.read()

        # note that dimensionality of MTD is determined by potential_center string
        mtd_output_layer_string = ['l_2_out_%d' %
                                   item for item in range(len(potential_center))]
        mtd_output_layer_string = ','.join(mtd_output_layer_string)
        mtd_sigma_string = ','.join([str(args.MTD_sigma)
                                    for _ in range(len(potential_center))])
        if args.MTD_WT:
            mtd_well_tempered_string = 'TEMP=%d BIASFACTOR=%f' % (
                args.temperature, args.MTD_biasfactor)
        else:
            mtd_well_tempered_string = ""
        plumed_force_string += """
        metad: METAD ARG=%s PACE=%d HEIGHT=%f SIGMA=%s FILE=temp_MTD_hills.txt %s
        PRINT STRIDE=%d ARG=%s,metad.bias FILE=temp_MTD_out.txt
        """ % (mtd_output_layer_string, args.MTD_pace, args.MTD_height, mtd_sigma_string, mtd_well_tempered_string,
               record_interval, mtd_output_layer_string)
        system.addForce(PlumedForce(plumed_force_string))
    elif args.bias_method == "TMD":  # targeted MD
        # TODO: this is temporary version
        from openmmplumed import PlumedForce
        kappa_string = str(args.force_constant)
        plumed_force_string = """
rmsd: RMSD REFERENCE=../resources/1y57_TMD.pdb TYPE=OPTIMAL
restraint: MOVINGRESTRAINT ARG=rmsd AT0=0.4 STEP0=0 KAPPA0=%s AT1=0 STEP1=%d KAPPA1=%s
PRINT STRIDE=500 ARG=* FILE=COLVAR
            """ % (kappa_string, total_number_of_steps, kappa_string)
        system.addForce(PlumedForce(plumed_force_string))
    elif args.bias_method == "US_on_ANN_plumed":
        # in this case, all ANN related parts (including scripts for inputs) have been stored in
        # args.plumed_file, only need to add biasing plumed script for umbrella sampling
        from openmmplumed import PlumedForce
        with open(args.plumed_file, 'r') as f_in:
            plumed_force_string = f_in.read()
        arg_string = ','.join(
            ['ann_force.%d' % _2 for _2 in range(len(potential_center))])
        pc_string = ','.join([str(_2) for _2 in potential_center])
        kappa_string = ','.join([str(force_constant)
                                for _ in potential_center])
        plumed_force_string += """\nmypotential: RESTRAINT ARG=%s AT=%s KAPPA=%s""" % (
            arg_string, pc_string, kappa_string,
        )
        system.addForce(PlumedForce(plumed_force_string))
    elif args.bias_method == "plumed_other":
        from openmmplumed import PlumedForce
        with open(args.plumed_file, 'r') as f_in:
            plumed_force_string = f_in.read().strip() + args.plumed_add_string
        system.addForce(PlumedForce(plumed_force_string))
    else:
        raise Exception('bias method error')
    # end add custom force
    
    integrator = VerletIntegrator(time_step*picoseconds)

    if flag_random_seed:
        integrator.setRandomNumberSeed(1)  # set random seed
    
    # define which platform to run simulation on 
    platform = Platform.getPlatformByName(args.platform)
    if args.platform == "CUDA":
        simulation = Simulation(
                modeller.topology,
                system,
                integrator,
                platform)
    else:
        simulation = Simulation(
            modeller.topology,
            system,
            integrator,
            platform)
    # print "positions = "
    # print (modeller.positions)
    simulation.context.setPositions(modeller.positions)
    print(datetime.datetime.now())

    if args.starting_checkpoint != 'none':
        if args.starting_checkpoint == "auto":  # restart from checkpoint if it exists
            if os.path.isfile(checkpoint_file):
                print("resume simulation from %s" % checkpoint_file)
                simulation.loadCheckpoint(checkpoint_file)
        else:
            print("resume simulation from %s" % args.starting_checkpoint)
            # the topology is already set by pdb file, and the positions in the pdb file will be overwritten by those in the starting_checkpoing file
            simulation.loadCheckpoint(args.starting_checkpoint)

    if args.minimize_energy:
        print('begin Minimizing energy...')
        print(datetime.datetime.now())
        simulation.minimizeEnergy()
        print('done minimizing energy.')
        print(datetime.datetime.now())
    else:
        print('energy minimization not required')

    print("begin equilibrating...")
    print(datetime.datetime.now())
    simulation.step(args.equilibration_steps)
    previous_distance_to_potential_center = 100
    current_distance_to_potential_center = 90
    if args.auto_equilibration:
        distance_change_tolerance = 0.05

        while abs(previous_distance_to_potential_center - current_distance_to_potential_center) > distance_change_tolerance:
            temp_pdb_reporter_file_for_auto_equilibration = pdb_reporter_file.replace(
                '.pdb', '_temp.pdb')
            simulation.reporters.append(PDBReporter(
                temp_pdb_reporter_file_for_auto_equilibration, record_interval))
            simulation.step(args.equilibration_steps)
            previous_distance_to_potential_center = current_distance_to_potential_center
            current_distance_to_potential_center = get_distance_between_data_cloud_center_and_potential_center(
                temp_pdb_reporter_file_for_auto_equilibration)
            subprocess.check_output(
                ['rm', temp_pdb_reporter_file_for_auto_equilibration])
            print("previous_distance_to_potential_center =  %f\ncurrent_distance_to_potential_center = %f" % (
                previous_distance_to_potential_center, current_distance_to_potential_center
            ))

    print("done equilibration")
    print(datetime.datetime.now())

    if out_format == '.pdb':
        simulation.reporters.append(PDBReporter(
            pdb_reporter_file, record_interval))
    elif out_format == '.dcd':
        simulation.reporters.append(DCDReporter(
            pdb_reporter_file.replace('.pdb', '.dcd'), record_interval))
    simulation.reporters.append(StateDataReporter(state_data_reporter_file,
        record_interval,
        time=True,
        step=True,
        potentialEnergy=True,
        kineticEnergy=True,
        speed=True,
        temperature=True,
        progress=True,
        remainingTime=True,
        volume=True,
        density=True,
        totalSteps=number_of_simulation_steps + args.equilibration_steps,
        ))
    print("begin production run...")
    print(datetime.datetime.now())
    simulation.step(number_of_simulation_steps)
    print("done production")
    print(datetime.datetime.now())
    
    if args.checkpoint:
        Helper_func.backup_rename_file_if_exists(checkpoint_file)
        simulation.saveCheckpoint(checkpoint_file)

    print('Done!')
    print(datetime.datetime.now())
    return pdb_reporter_file

def run_simulation_gromacs(force_constant, number_of_simulation_steps):
    '''
    This function runs the biased simulations for molecular systems adsorbed on a surface.
    
    The function is similar to the 'run_simulation' function but it includes an
    additional biasing force due to the repulsive potential (WCA potential) which
    prevents the protein from desorbing significantly away from the surface. It also has
    the option of running biased simulations from previously sampled configurations.
    '''
    print(('The folder to store output simulation files:' + '\n' +
        folder_to_store_output_files + '\n'))

    # create directory to store biased simulation trajectories if it does not exist
    if not os.path.exists(folder_to_store_output_files):
        try:
            os.makedirs(folder_to_store_output_files)
        except:
            pass
    assert(os.path.exists(folder_to_store_output_files))  # confirm directory exists
    
    pdb_reporter_file = '%s/output_fc_%s_pc_%s_T_%d_%s_%s.pdb'  % (
        folder_to_store_output_files,
        force_constant,
        str(potential_center).replace(' ', ''),
        temperature,
        args.whether_to_add_water_mol_opt,
        args.ensemble_type)

    polymer_setup = None
    if args.molecule == 'Hydrophobic_polymer':
        if config_module.CONFIG_40 == 'no_water':
            polymer_setup = '../target/system_setup/hydrophobic_polymer'
            polymer_structure = polymer_setup + '/conf/hydr-poly-26n-tip4p05-0arg-vac-ua.gro'
            polymer_topology = polymer_setup + '/topol/hydr-poly-26n-tip4p05-0arg-vac-ua.top'
        elif config_module.CONFIG_40 in ('explicit', 'water_already_included'):
            polymer_setup = '../target/system_setup/hydrophobic_polymer_water'
            polymer_structure = polymer_setup + '/conf/polymer-tip3p-water.gro'
            polymer_topology = polymer_setup + '/topol/polymer-tip3p-topol.top'
        else:
            raise ValueError('Polymer simulations require no_water, explicit or water_already_included')
        if config_module.CONFIG_40 == 'no_water' and args.ensemble_type != 'NVT':
            raise ValueError('Use NVT for the vacuum polymer configuration')
    if args.starting_pdb_file == 'auto':
        if args.molecule == 'Trp_cage_graphene':
            input_pdb_file_of_molecule = '../target/system_setup/Trp_cage_graphene/solv_trp_cage_gra_neutral.gro'
        elif args.molecule == 'Alanine_dipeptide_on_graphene':
            input_pdb_file_of_molecule = f'../target/system_setup/Alanine_dipeptide_on_graphene/solv_ala_dip_gra_neutral.gro'
        elif args.molecule == 'Alanine_dipeptide':

            # if explicit solvent
            if config_module.CONFIG_40 == 'explicit':
                input_pdb_file_of_molecule = f'../target/system_setup/Alanine_dipeptide_water/solv_ala_dip_neutral.gro'
            elif config_module.CONFIG_40 == 'no_water':
                input_pdb_file_of_molecule = f'../target/system_setup/Alanine_dipeptide/ala_dip_neutral.gro'
        elif args.molecule == 'Lk_alpha_14':
            input_pdb_file_of_molecule = '../target/system_setup/lk_alpha_14_water/solv_lk_alpha_14_neutral.gro'
        elif args.molecule == 'Lk_alpha_14_on_silica':
            input_pdb_file_of_molecule = '../target/system_setup/lk_alpha_14_on_silica/confout_whole.gro'
        elif args.molecule == 'Hydrophobic_polymer':
            input_pdb_file_of_molecule = polymer_structure
        else:
            raise TypeError("The default starting file for this molecule is not defined")
    else:
        input_pdb_file_of_molecule = args.starting_pdb_file
        pdb_reporter_file = pdb_reporter_file.split('.pdb')[0] + '_sf_%s.pdb' % \
            args.starting_pdb_file.split('_sf_')[0].split(
                '.gro')[0].split('/')[-1]   # 'sf' means 'starting_from'
    print("Pdb used for initial configuration: \n %s" % input_pdb_file_of_molecule)
    
    if args.starting_frame != 0:
        pdb_reporter_file = pdb_reporter_file.split(
            '.pdb')[0] + '_ff_%d.pdb' % args.starting_frame   # 'ff' means 'from_frame'

    if not args.out_traj is None:
        pdb_reporter_file = args.out_traj

    state_data_reporter_file = pdb_reporter_file.replace(
        'output_fc', 'report_fc').replace('.pdb', '.txt')
    checkpoint_file = pdb_reporter_file.replace(
        'output_fc', 'checkpoint_fc').replace('.pdb', '.chk')
    if args.fast_equilibration:
        checkpoint_file = checkpoint_file.replace(
            str(force_constant), str(args.force_constant))

    # check existence
    for item_filename in [pdb_reporter_file, state_data_reporter_file]:
        Helper_func.backup_rename_file_if_exists(item_filename)

    flag_random_seed = 0                      # whether we need to fix this random seed
    time_step = config_module.CONFIG_22       # simulation time step, in ps

    #breakpoint() # confirm that that correct index of backbone atoms is selected
    index_of_backbone_atoms = config_module.get_mol_param(
            config_module.CONFIG_57,
            molecule_name = config_module.CONFIG_30)

    layer_types = config_module.CONFIG_27
    simulation_constraints = HBonds
    starting_structure_file = ''

    # specify topology file
    if args.molecule == 'Trp_cage_graphene':
        top_file = "../target/system_setup/Trp_cage_graphene/topol_nomass.top"
    elif args.molecule == 'Alanine_dipeptide_on_graphene':
        top_file = "../target/system_setup/Alanine_dipeptide_on_graphene/topol_nomass.top"
    elif args.molecule == 'Alanine_dipeptide':
        # if explicit solvent
        if config_module.CONFIG_40 == 'explicit':
            top_file = "../target/system_setup/Alanine_dipeptide_water/topol.top"
        elif config_module.CONFIG_40 == 'no_water':
            top_file = "../target/system_setup/Alanine_dipeptide/topol.top"
    elif args.molecule == 'Lk_alpha_14':
        top_file = "../target/system_setup/lk_alpha_14_water/topol.top"
    elif args.molecule == 'Lk_alpha_14_on_silica':
        top_file = "../target/system_setup/lk_alpha_14_on_silica/topol_theirs_hydroxyl_oh.top"
    elif args.molecule == 'Hydrophobic_polymer':
        top_file = polymer_topology
    else:
        raise Exception(
                "File with desired atoms names is not specified for this molecule type" +
                " \n add this file in the conditional statement above")

    # specify forcefield file
    if args.molecule == 'Trp_cage_graphene':
       force_field_dir = '../target/system_setup/Trp_cage_graphene/amber99sb-ildn.ff/'
    elif args.molecule == 'Alanine_dipeptide_on_graphene':
       force_field_dir = '../target/system_setup/Alanine_dipeptide_on_graphene/amber99.ff/'
    elif args.molecule == 'Alanine_dipeptide':
        # if explicit solvent
        if config_module.CONFIG_40 == 'explicit':
            force_field_dir = '../target/system_setup/Alanine_dipeptide_water/charmm36-jul2017.ff/'
        elif config_module.CONFIG_40 == 'no_water':
            force_field_dir = '../target/system_setup/Alanine_dipeptide/amber99sb.ff/'
    elif args.molecule == 'Lk_alpha_14':
       force_field_dir = '../target/system_setup/lk_alpha_14_water/charmm36-nov2016.ff/'
    elif args.molecule == 'Lk_alpha_14_on_silica':
       force_field_dir = '../target/system_setup/lk_alpha_14_on_silica/charmm36-nov2016.ff/'
    elif args.molecule == 'Hydrophobic_polymer':
       force_field_dir = polymer_setup + '/topol/all-atom-charmm22-polymer.ff'
    else:
        raise Exception("Forcefield file for system is not specified" +
                " \n add this file in the conditional statement above")
    #breakpoint() # correct where the force field file should be 
  
    # correct the atom names in the input file if it is type 'pdb'
    if '.pdb' in input_pdb_file_of_molecule:
        # create new gro file w/ correct atom names 
        # the output pdb from OpenMM has atom names that do not match amber
        # FF. This change causes an issue to the OpenMM gromacs reader
        if args.molecule == 'Trp_cage_graphene':
            atom_name_file = "../target/system_setup/Trp_cage_graphene/solv_trp_cage_gra_neutral.gro"
        elif args.molecule == 'Alanine_dipeptide_on_graphene':
            atom_name_file = "../target/system_setup/Alanine_dipeptide_on_graphene/solv_ala_dip_gra_neutral.gro"
        else:
            raise Exception(
                    "File with desired atoms names is not specified for this molecule\n"
                    + "type add this file in the if/else statement above")
        u = mda.Universe(atom_name_file, input_pdb_file_of_molecule)
        new_starting_gro = (
                #args.starting_pdb_file.split('.pdb')[0].split('/')[-1]
                input_pdb_file_of_molecule.split('.pdb')[0]
                + '_sf_'
                + str(args.starting_frame)
                + '.gro')

        # set the dimensions of unit cell as that info is not in starting pdb 
        if args.molecule == 'Trp_cage_graphene':
            x_dim = 42.600  # Angstroms  
            y_dim = 41.8117  # Angstroms
            z_dim = 100.00  # Angstroms
        elif args.molecule == 'Alanine_dipeptide_on_graphene':
            x_dim = 42.600  # Angstroms  
            y_dim = 41.8117  # Angstroms
            z_dim = 100.00  # Angstroms
        else:
            raise Exception(
                    f"Box dimensions for {args.molecule} molecule type need to be specified")
        dim = [x_dim, y_dim, z_dim, 90, 90, 90]  # last three entries are angles
        transform = transformations.boxdimensions.set_dimensions(dim)
        u.trajectory.add_transformations(transform)
        
        # write the coordinates of the specific starting frame to file
        u.trajectory[args.starting_frame]
        selected_atoms = u.select_atoms("all")
        with mda.Writer(new_starting_gro, selected_atoms.n_atoms) as W:
            W.write(selected_atoms)

        starting_structure_file = new_starting_gro
        print((f'created this file for starting configuration of biased simulation: \n' + 
            starting_structure_file + '\n'))
        gro = GromacsGroFile(starting_structure_file)
        #breakpoint() # fix the file paths for topology below or verify it is correct valuek
        top = GromacsTopFile(
                top_file,
                periodicBoxVectors=gro.getPeriodicBoxVectors(),
                includeDir = force_field_dir
                )
        system = top.createSystem(
                nonbondedMethod=PME,
                nonbondedCutoff=1*nanometers,
                constraints=simulation_constraints)
    else:
        starting_structure_file = input_pdb_file_of_molecule
        #breakpoint()
        gro = GromacsGroFile(starting_structure_file)
        #breakpoint()
        top = GromacsTopFile(
                top_file,
                periodicBoxVectors=gro.getPeriodicBoxVectors(),
                includeDir = force_field_dir)
        system = top.createSystem(
                nonbondedMethod=PME,
                nonbondedCutoff=1*nanometers,
                constraints=simulation_constraints)
    
    if args.molecule == 'Hydrophobic_polymer':
        for force in system.getForces():
            if hasattr(force, 'setUseDispersionCorrection'):
                force.setUseDispersionCorrection(False)

    # define the integrator for the simulation
    integrator = NoseHooverIntegrator(0.002*picoseconds)
    # identify indices of specific atomic groups to apply separate temp coupling
    #breakpoint()
    if args.molecule == 'Trp_cage_graphene':
        peptide_atoms = list(range(0, 304))
        graphene = list(range(304, 984))
        water = list(range(984, 14097))
    elif args.molecule == 'Alanine_dipeptide_on_graphene':
        peptide_atoms = list(range(0, 22))
        graphene = list(range(22, 702))
        water = list(range(702, 14067))
    elif args.molecule == 'Alanine_dipeptide':
        # if explicit solvent
        if config_module.CONFIG_40 == 'explicit':
            peptide_atoms = list(range(0, 22))
            water = list(range(22, 1522))
        elif config_module.CONFIG_40 == 'no_water':
            peptide_atoms = list(range(0, 22))
    elif args.molecule == 'Lk_alpha_14':
        peptide_atoms = list(range(0,287))
        water = list(range(287,8948))
    elif args.molecule == 'Lk_alpha_14_on_silica':
        peptide_atoms = list(range(0,287))
        water = list(range(7679,45044))
    elif args.molecule == 'Hydrophobic_polymer':
        peptide_atoms = list(range(0,26))
    else:
        raise Exception(
                f"Temp coupling groups for {args.molecule} need to be specified")
    integrator.addSubsystemThermostat(
            peptide_atoms,
            thermostatedPairs=[],
            temperature=300, 
            relativeTemperature=300,
            collisionFrequency=0.2/picoseconds,
            relativeCollisionFrequency=0.2/picoseconds)
    if (config_module.CONFIG_40 in ('explicit', 'water_already_included')
            and args.molecule != 'Hydrophobic_polymer'):
        integrator.addSubsystemThermostat(
                water,
                thermostatedPairs=[],
                temperature=300,
                relativeTemperature=300,
                collisionFrequency=1/picoseconds,
                relativeCollisionFrequency=1/picoseconds)
    if flag_random_seed:
        integrator.setRandomNumberSeed(1)  # set random seed

    if args.molecule == 'Hydrophobic_polymer' and config_module.CONFIG_40 in ('explicit', 'water_already_included'):
        integrator = LangevinIntegrator(300*kelvin, 1/picosecond, 0.002*picoseconds)
        if flag_random_seed:
            integrator.setRandomNumberSeed(1)

    # define which platform to run simulation on 
    platform = Platform.getPlatformByName(args.platform)

    # if a biasing force in latent space is to be applied, load the force module to 
    # compute the biasing force (ANNForce)
    if float(force_constant) != 0:
        # load the plugin from specific directory
        if config_module.CONFIG_25:
            platform.loadPluginsFromDirectory(config_module.CONFIG_25)
        # platform.loadPluginLibrary(
        from ANN import ANN_Force
        # if args.platform == 'CUDA':
        #     platform.loadPluginLibrary(
    
    ## define additional (custom) forces to apply to the simulation 
    if args.bias_method == "US":
        if float(force_constant) != 0:
            force = ANN_Force()
            force.set_layer_types(layer_types)
            force.set_data_type_in_input_layer(args.data_type_in_input_layer)
            force.set_list_of_index_of_atoms_forming_dihedrals_from_index_of_backbone_atoms(
                index_of_backbone_atoms)
            force.set_index_of_backbone_atoms(index_of_backbone_atoms)
            if args.data_type_in_input_layer == 2:
                force.set_list_of_pair_index_for_distances(config_module.CONFIG_80)
            force.set_num_of_nodes(num_of_nodes)
            force.set_potential_center(potential_center)
            force.set_force_constant(float(force_constant))
            unit_scaling = 1.0  # TODO: check unit scaling
            # since default unit is nm in OpenMM
            force.set_scaling_factor(float(scaling_factor) / unit_scaling)
            temp_coeffs, temp_bias = np.load(
                autoencoder_info_file, allow_pickle=True)

            # TODO: need to fix following for multi-hidden layer cases
            # temp_coeffs = [ast.literal_eval(content[0].strip())[
            #     0], ast.literal_eval(content[1].strip())[0]]
            # temp_bias = [ast.literal_eval(content[2].strip())[
            #     0], ast.literal_eval(content[3].strip())[0]]
            for item_layer_index in [0, 1]:
                assert (len(temp_coeffs[item_layer_index]) ==
                        num_of_nodes[item_layer_index] * num_of_nodes[item_layer_index + 1]), \
                    (len(temp_coeffs[item_layer_index]),
                     num_of_nodes[item_layer_index], num_of_nodes[item_layer_index + 1])
                assert (len(temp_bias[item_layer_index]) == num_of_nodes[item_layer_index + 1]), (len(
                    temp_bias[item_layer_index]), num_of_nodes[item_layer_index + 1])

            force.set_coeffients_of_connections(
                [item_w.tolist() for item_w in temp_coeffs])
            force.set_values_of_biased_nodes(
                [item_w.tolist() for item_w in temp_bias])

            system.addForce(force)

    # add WCA potential to keep protein on graphene surface
    if config_module.CONFIG_83 == True:
        
        if args.molecule in ['Trp_cage_graphene', 'Alanine_dipeptide_on_graphene']:
            Z_cutoff = 5.509
        elif args.molecule in ['Lk_alpha_14_on_silica']:
            Z_cutoff = 7.00
        else:
            raise Exception(
                    f"Z_cutoff for this molecule type is not defined")
        force = CustomExternalForce(
            'step(z-Z_cutoff) * (4*eps*((sig/z)^12 - (sig/z)^6)+eps)')
        force.addGlobalParameter('Z_cutoff', Z_cutoff)
        force.addGlobalParameter('eps', 50000)
        force.addGlobalParameter('sig', Z_cutoff / 2**(1/6.0))
        system.addForce(force)
        # define which atoms the custom force should be applied to
        for i in peptide_atoms:
            force.addParticle(i, [])

    # create the simulation object 
    if 'pdb' in starting_structure_file:
        simulation = Simulation(pdb.getTopology(), system, integrator, platform)
        simulation.context.setPositions(pdb.getPositions())
    elif 'gro' in starting_structure_file:
        #breakpoint()
        simulation = Simulation(top.topology, system, integrator, platform)
        simulation.context.setPositions(gro.positions)
    else:
        filetype = args.starting_pdb_file.split('.')[-1]
        raise TypeError("This coordinate file type " + filetype + "is not supported.")
    
    #print(f'Starting biased simulation now: {datetime.datetime.now()}')
    if args.starting_checkpoint != 'none':
        if args.starting_checkpoint == "auto":  # restart from checkpoint if it exists
            if os.path.isfile(checkpoint_file):
                print("resume simulation from %s" % checkpoint_file)
                simulation.loadCheckpoint(checkpoint_file)
        else:
            print("resume simulation from %s" % args.starting_checkpoint)
            # the topology is already set by pdb file, and the positions in the pdb file will be overwritten by those in the starting_checkpoing file
            simulation.loadCheckpoint(args.starting_checkpoint)

    if args.minimize_energy:
        print('begin energy minimization...')
        print(datetime.datetime.now())
        simulation.minimizeEnergy()
        print('done minimizing energy. \n')
        print(datetime.datetime.now())
    else:
        print('energy minimization not required')

    simulation.context.setVelocitiesToTemperature(300*kelvin)
    print("begin equilibration...")
    print(datetime.datetime.now())

    ### this section needs to be modified - Varun 2/26/23 - also in run_simulation
    previous_distance_to_potential_center = 100  # store distance to PC before equil
    simulation.step(args.equilibration_steps)
    current_distance_to_potential_center = 90
    if args.auto_equilibration:
        distance_change_tolerance = 0.05
        while (
                abs(previous_distance_to_potential_center
                    - current_distance_to_potential_center) > distance_change_tolerance):
            temp_pdb_reporter_file_for_auto_equilibration = pdb_reporter_file.replace(
                '.pdb', '_equil.pdb')
            simulation.reporters.append(PDBReporter(
                temp_pdb_reporter_file_for_auto_equilibration, record_interval))
            simulation.step(args.equilibration_steps)
            previous_distance_to_potential_center = current_distance_to_potential_center
            current_distance_to_potential_center = get_distance_between_data_cloud_center_and_potential_center(
                temp_pdb_reporter_file_for_auto_equilibration)
            #subprocess.check_output(
                #['rm', temp_pdb_reporter_file_for_auto_equilibration])
            print("previous_distance_to_potential_center =  %f\ncurrent_distance_to_potential_center = %f" %
                    (previous_distance_to_potential_center,
                        current_distance_to_potential_center))

    print("done equilibrating \n")
    print(datetime.datetime.now())

    print("begin production")
    simulation.currentStep = 0

    if out_format == '.pdb':
        simulation.reporters.append(PDBReporter(pdb_reporter_file, record_interval))
    elif out_format == '.dcd':
        simulation.reporters.append(DCDReporter(pdb_reporter_file.replace('.pdb', '.dcd'),
            record_interval))
    simulation.reporters.append(
            StateDataReporter(state_data_reporter_file,
                record_interval,
                time=True,
                step=True,
                potentialEnergy=True,
                kineticEnergy=True,
                speed=True,
                temperature=True,
                progress=True,
                remainingTime=True,
                volume=True,
                density=True,
                totalSteps=number_of_simulation_steps + args.equilibration_steps))
    simulation.step(number_of_simulation_steps)
    print("done production \n")
    print(datetime.datetime.now())
    
    if args.checkpoint:
        Helper_func.backup_rename_file_if_exists(checkpoint_file)
        simulation.saveCheckpoint(checkpoint_file)

    print('Done with biased simulation!')
    print(datetime.datetime.now())
    return pdb_reporter_file

def get_distance_between_data_cloud_center_and_potential_center(pdb_file):
    
    # get the coordinates of ANN atoms by first generating the npy file
    molecule_type=Sutils.create_subclass_instance_using_name(config_module.CONFIG_30)
    coor_file = molecule_type.generate_coordinates_from_pdb_files(
            config_file = args.config_file, 
            path_for_pdb = pdb_file)[0]
    temp_network = autoencoder.load_from_pkl_file(args.autoencoder_file)
    #print(coor_file)
    this_simulation_data = single_biased_simulation_data(
        temp_network,
        coor_file,
        args.config_file)  # create a 'single_biased_simulation' object
    offset = this_simulation_data.get_offset_between_potential_center_and_data_cloud_center(
        input_data_type)
    if config_module.CONFIG_17[1] == "Circular":
        offset = [min(abs(item), abs(item + 2 * np.pi),
                      abs(item - 2 * np.pi)) for item in offset]
        print("circular offset")
    print('offset = %s' % str(offset))
    distance = sqrt(sum([item * item for item in offset]))
    return distance

# def get_num_of_water_molecules(filename,molecule_name,num_water_atoms):
#     with open(filename, "r") as file:
#         count=(sum (1 for line in file if any(word in line for word in [molecule_name]))
#     num_water_molecules=count/num_water_atoms
#     return num_water_molecules

def main():
    simulation_func = run_simulation_gromacs
    if not args.fc_adjustable:
        if args.fast_equilibration:
            temp_eq_force_constants = [
                args.force_constant * item for item in [5, 3, 2, 1.5, 1.2]]
            temp_eq_num_steps = [int(total_number_of_steps * item)
                                 for item in [0.02, 0.05, 0.05, 0.1, 0.1]]
            for item_1, item_2 in zip(temp_eq_force_constants, temp_eq_num_steps):
                temp_eq_pdb = simulation_func(item_1, item_2)
                if args.remove_eq_file:
                    subprocess.check_output(['rm', temp_eq_pdb])

        pdb_file = simulation_func(args.force_constant, total_number_of_steps)
    else:
        force_constant = args.force_constant
        distance_of_data_cloud_center = float("inf")
        while (force_constant < args.max_fc and
                distance_of_data_cloud_center > args.distance_tolerance):
            if args.remove_previous:
                try:
                    command = 'rm %s/*%s*' % (folder_to_store_output_files,
                                              str(potential_center).replace(' ', ''))
                    command = command.replace('[', '').replace(']', '')
                    subprocess.check_output(command, shell=True)
                    print("removing previous results...")
                except:
                    pass
            pdb_file = simulation_func(force_constant, total_number_of_steps)
            if config_module.CONFIG_40 == 'explicit':
                molecule_type = Sutils.create_subclass_instance_using_name(
                        config_module.CONFIG_30)
                molecule_type.remove_water_mol_and_Cl_from_pdb_file(
                        folder_for_pdb = pdb_file,
                        preserve_original_file = True)
                pdb_file = pdb_file.split('.pdb')[0] + '_rm_tmp.pdb'
            distance_of_data_cloud_center = get_distance_between_data_cloud_center_and_potential_center(
                pdb_file)
            force_constant += args.fc_step
            print("distance_between_data_cloud_center_and_potential_center = %f" %
                  distance_of_data_cloud_center)

if __name__ == '__main__':
    main()
