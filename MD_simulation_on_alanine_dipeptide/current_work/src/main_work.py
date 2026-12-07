from src.ANN_simulation import *
import argparse
import sys
import warnings
import importlib
import os
import shutil
import glob
# suppress some MDAnalysis warnings about PSF files
#warnings.filterwarnings('ignore')

parser = argparse.ArgumentParser()
parser.add_argument("--starting_index",
        type=int, default=1,
        help="index of starting iteration")
parser.add_argument("--num_of_iterations",
        type=int, default=1,
        help="number of iterations to run")
parser.add_argument("--starting_network_file",
        type=str, default=None,
        help="the network to start with")
parser.add_argument("--training_interval",
        type=int, default=1,
        help="training interval")
parser.add_argument("--config_file",
        required=True,
        help="config file of the system")
parser.add_argument("--type_of_run",
        required=True,
        help="Choose between regular, intermediate, and terminal autoencoder for the given run")
parser.add_argument("--basin_run_path",
                    default=None)

args = parser.parse_args()

#Copy the config file to src directory
#Some paths inside config file are setup\
#relative to src
if not args.config_file.split("/")[-1] in os.listdir(os.getcwd()):
    shutil.copy(args.config_file,os.getcwd())

#Remove .py from config file string\
#to make it compatible for being read\
#into import_module 
args.config_file=args.config_file.split("/")[-1][:-3]

pre_config, post_config = args.config_file.split("config_", 1)

#Make a run-specific folder in the target directory\
#using an identifier

#String after config_ in the config filename \
#will be used as an identifer for the give run

dir_path=os.path.join(os.getcwd(),"../target/",post_config)


if args.type_of_run=="regular":
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
        os.makedirs(os.path.join(dir_path,"history"))
        os.makedirs(os.path.join(dir_path,"slurm_output"))
        assert args.basin_run_path is not None, "Please provide a path to your basin runs"
        if os.path.exists(args.basin_run_path):
            basin_run_dest=os.path.join(dir_path,"basin_runs")
            if os.path.isdir(args.basin_run_path):
                shutil.copytree(args.basin_run_path,basin_run_dest)
            elif os.path.isfile(args.basin_run_path):
                os.makedirs(basin_run_dest)
                shutil.copy2(args.basin_run_path,basin_run_dest)
            else:
                raise Exception("Something went wrong in copying basin run files")
        else:
            raise FileNotFoundError(f'File {args.basin_run_path} does not exist. Please check and run again.')
    else:
        raise FileExistsError(f'Directory {dir_path} already exists. Please delete that directory or use a different config file name.')

    
    print(f'Existing filles in {dir_path} folder:\n,{os.listdir(dir_path)}')

    network_folders=glob.glob(os.path.join(dir_path,'network_*'))
    trained_network_files=files=glob.glob(os.path.join(dir_path,'trained_network*'))
    aligned_files=glob.glob(os.path.join(dir_path,'*aligned*'))
    npy_files=glob.glob(os.path.join(dir_path,'*npy'))
    print(f'Deleting... \n {network_folders}\n,{trained_network_files}\n,{aligned_files}\n,{npy_files}\n')
    for ref_string in [network_folders,trained_network_files,aligned_files,npy_files]:
        for file in ref_string:
            if os.path.isdir(file):
                shutil.rmtree(file)
            elif os.path.exists(file):
                os.remove(file)
    
# Open a file to redirect warnings to
# with open('warnings_from_main_work.txt', 'w') as f:
#     # Set the filter to always capture warnings
#     warnings.filterwarnings('always', category=UserWarning)

#     # Redirect warnings to the file
#     warnings.catch_warnings()
#     warnings.showwarning = lambda message, category, filename, lineno, file=f, line=None: \
#             file.write(f"{filename}:{lineno}: {category.__name__}: {message}\n")

#     # Code that produces warnings
#     if args.starting_network_file is None:
#         starting_network = None
#     else:
#         starting_network = autoencoder.load_from_pkl_file(args.starting_network_file)

#     config_module=importlib.import_module(args.config_file)
    
#     init_iter = iteration(
#         index = args.starting_index,
#         network = starting_network,
#         config_module=config_module)
#     a = simulation_with_ANN_main(
#             num_of_iterations = args.num_of_iterations,
#             initial_iteration = init_iter,
#             training_interval=args.training_interval,
#             type_of_run=args.type_of_run,
#             config_module=config_module)
#     a.run_mult_iterations()
    
#     print("Done main work!")

# Code that produces warnings
if args.starting_network_file is None:
    starting_network = None
else:
    starting_network = autoencoder.load_from_pkl_file(args.starting_network_file)

init_iter = iteration(
    index = args.starting_index,
    network = starting_network,
    config_file=args.config_file,
    dir_path=dir_path)

a = simulation_with_ANN_main(
        num_of_iterations = args.num_of_iterations,
        initial_iteration = init_iter,
        training_interval=args.training_interval,
        type_of_run=args.type_of_run,
        config_file=args.config_file,
        dir_path=dir_path)

a.run_mult_iterations()

print("Done main work!")
