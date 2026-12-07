"""
train autoencoder and save into file
this file is typically used for running training in an iteration
"""

import argparse
import numpy as np
import importlib
import types

from src.autoencoders import autoencoder
from src.coordinates_data_files_list import coordinates_data_files_list
from src.molecule_spec_sutils import (
        Sutils,
        Trp_cage,
        Alanine_dipeptide,
        Trp_cage_graphene,
        Alanine_dipeptide_on_graphene,
        Lk_alpha_14,
        Lk_alpha_14_on_silica,
        Hydrophobic_polymer)
from src.autoencoders import autoencoder_Keras, autoencoder_torch 

def get_data_from_folder(temp_folder, input_type, output_type, training_interval=1, config_file=None):

    # create a coordinate_data_files_list using the list of directories containing trajectory data 
    my_coor_data_obj = coordinates_data_files_list(
            list_of_dir_of_coor_data_files=[
                folder.strip() for folder in temp_folder.split()], config_file=config_file)

    # returns a 'coordinate_data_files_list' object with the files that are not aligned
    coor_data_obj_input = my_coor_data_obj.create_sub_coor_data_files_list_using_filter_conditional(lambda x: not 'aligned' in x)
   
    config_module=importlib.import_module(config_file)
    molecule_type=Sutils.create_subclass_instance_using_name(config_module.CONFIG_30)

    #if config_module.config_module.CONFIG_30 == 'Trp_cage_graphene':
    #    coor_data_obj_input = coor_data_obj_input.create_sub_coor_data_files_list_using_filter_conditional(lambda x: '_rm_tmp' in x)
    print('\n')
    print(f'coordinate files used for input of autoencoder:')
    print(*coor_data_obj_input._list_of_coor_data_files, sep='\n')
    print(f'total number of files : {len(coor_data_obj_input._list_of_coor_data_files)}')

    ## commands for input data 
    if input_type == 'cossin':
        data_set = np.array(molecule_type.get_many_cossin_from_coordinates_in_list_of_files(
            coor_data_obj_input.get_list_of_coor_data_files(),
            step_interval=training_interval))
    elif input_type == 'Cartesian':
        scaling_factor = config_module.CONFIG_49
        data_set = coor_data_obj_input.get_coor_data(scaling_factor)
        print(f'input data set size (number of configurations): {len(data_set)} \n')
        data_set = data_set[::training_interval]
        #if CONFIG_30 == 'Trp_cage_graphene':
        #    breakpoint() # check with remove_translation method called, is it correct?
            # check for Trp_cage_graphene -- it has it's own method 
            # if so, remove the if/else statemetns below
        data_set = molecule_type.remove_translation(data_set)
        assert (Sutils.check_center_of_mass_is_at_origin(data_set))
        #if not isinstance(molecule_type, Trp_cage_graphene):
        #    data_set = Sutils.remove_translation(data_set)
        #    assert (Sutils.check_center_of_mass_is_at_origin(data_set))
        #else:
        #    data_set = Trp_cage_graphene.remove_translation(data_set)
        #    assert (Sutils.check_center_of_mass_is_at_origin(data_set))
    elif input_type == 'pairwise_distance':
        data_set = np.array(Sutils.get_non_repeated_pairwise_distance(
            coor_data_obj_input.get_list_of_corresponding_pdb_dcd(),
            step_interval=training_interval,
            atom_selection=config_module.CONFIG_73)) / config_module.CONFIG_49
    else:
        raise Exception('error input type')

    if output_type == 'cossin':
        output_data_set = np.array(
                molecule_type.get_many_cossin_from_coordinates_in_list_of_files(
                    coor_data_obj_input.get_list_of_coor_data_files(),
                    step_interval=training_interval))
    elif output_type == 'Cartesian':
        scaling_factor = config_module.CONFIG_49
        alignment_coor_file_suffix_list = config_module.CONFIG_61

        # return output data w/ COM motion removed
        output_data_set = molecule_type.prepare_output_Cartesian_coor_with_multiple_ref_structures(
                [temp_folder],
                alignment_coor_file_suffix_list,
                scaling_factor,
                config_file=config_file)
        print(f'output data set size (number of configurations) {len(output_data_set)}')
        output_data_set = output_data_set[::training_interval]
        mixed_error_function = config_module.CONFIG_71  # TODO: refactor this part later

        if mixed_error_function:
            if config_module.CONFIG_30 == "Trp_cage":
                output_data_set_1 = Sutils.remove_translation(
                    output_data_set[:, list(range(9 * 1, 9 * 8))])  # mixed_err
                output_data_set_2 = Sutils.remove_translation(
                    output_data_set[:, list(range(180, 360))])
                output_data_set = np.concatenate([4.0 * output_data_set_1, output_data_set_2],
                                                 axis=1)  # TODO: may modify this relative weight later
            elif config_module.CONFIG_30 == "Src_kinase":
                output_data_set_1 = Sutils.remove_translation(
                    output_data_set[:, list(range(9 * 143, 9 * 170))])  # mixed_err
                output_data_set_2 = Sutils.remove_translation(
                    output_data_set[:, list(range(2358 + 9 * 43, 2358 + 9 * 58))])
                output_data_set = np.concatenate(
                    [output_data_set_1, output_data_set_2], axis=1)
   
        # verify that COM motion is removed from output data set
        # reminder: the data set only contains the atoms used for training
        assert (Sutils.check_center_of_mass_is_at_origin(output_data_set))
    
    elif output_type == 'pairwise_distance':
        output_data_set = np.array(Sutils.get_non_repeated_pairwise_distance(
            coor_data_obj_input.get_list_of_corresponding_pdb_dcd(), step_interval=training_interval,
            atom_selection=config_module.CONFIG_73)) / config_module.CONFIG_49
    elif output_type == 'combined':
        scaling_factor = config_module.CONFIG_49
        alignment_coor_file_suffix_list = config_module.CONFIG_61
        output_data_set = Sutils.prepare_output_Cartesian_coor_with_multiple_ref_structures(
            [temp_folder], alignment_coor_file_suffix_list, scaling_factor)
        output_data_set = output_data_set[::training_interval]
        mixed_error_function = config_module.CONFIG_71  # TODO: refactor this part later
        # assert mixed_error_function  # mixed error is required
        # if config_module.CONFIG_30 == "Trp_cage":
        #    output_data_set_1 = Sutils.remove_translation(
        #        output_data_set[:, list(range(9 * 1, 9 * 8))])  # mixed_err
        #    output_data_set_2 = Sutils.remove_translation(
        #        output_data_set[:, list(range(180, 360))])
        #    output_data_set = np.concatenate([4.0 * output_data_set_1, output_data_set_2],
        #                                     axis=1)  # TODO: may modify this relative weight later
        # else:
        #    raise Exception('not defined')
        # temp_output_data_set = np.array(Sutils.get_non_repeated_pairwise_distance(
        #    coor_data_obj_input.get_list_of_corresponding_pdb_dcd(), step_interval=args.training_interval,
        #    atom_selection=config_module.CONFIG_73)) / config_module.CONFIG_49
        # output_data_set = np.concatenate(
        #    [output_data_set, temp_output_data_set], axis=1)
    else:
        raise Exception('error output data type')

    return data_set, output_data_set


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=int,
                        help="index of autoencoder", default=0)
    parser.add_argument("--training_interval", type=int,
                        default=1, help="training interval")
    parser.add_argument("--num_of_trainings", type=int, default=None,
                        help="total number of trainings (and pick the best one to save)")
    parser.add_argument("--fraction_of_data_to_be_saved", type=float, default=1, 
                        help="fraction of input data to save, if --in_data is 'True'")
    parser.add_argument("--num_of_copies", type=int, default=None,
                        help="num of copies for data augmentation")
    parser.add_argument("--lr_m", type=str, default=None,
                        help="learning rate and momentum")
    parser.add_argument("--output_file", type=str,
                        help="file name to save autoencoder",
                        default=None)
    parser.add_argument('--data_folder', type=str,
                        help="folder containing training data",
                        required=True)
    parser.add_argument('--in_data', type=str,
                        help="npy file containing pre-computed input data",
                        default=None)
    parser.add_argument('--out_data', type=str, default=None,
                        help="npy file containing pre-computed output data, if in_data is not None while out_data is None, then out_data is set to be in_data")
    parser.add_argument('--node_num', type=str,
                        default=None, help="node number, the hidden layer dimensions are only applied if auto_dim is set to False")
    parser.add_argument('--batch_size', type=int,
                        default=None, help='batch size')
    parser.add_argument('--auto_dim', type=str, default=None,
                        help="automatically determine input/output dim based on data")
    parser.add_argument('--auto_scale', type=int, default=False,
                        help="automatically scale inputs and outputs")
    parser.add_argument('--save_to_data_files', type=str, default=None,
                        help="save training data to external files if it is not None, example: 'temp_in.npy,temp_out.npy' ")
    parser.add_argument('--lag_time', type=int, default=0,
                        help='lag time for time lagged autoencoder')
    parser.add_argument('--rec_loss_type', type=int, default=True,
                        help='0: standard rec loss, 1: lagged rec loss, 2: no rec loss (pytorch only)')
    parser.add_argument('--rec_weight', type=float, default=1.0,
                        help='weight of reconstruction loss (pytorch only)')
    parser.add_argument('--autocorr_weight', type=float, default=1.0,
                        help='weight of autocorrelation loss in the loss function (pytorch only)')
    parser.add_argument('--pearson_weight', type=float, default=None,
                        help='weight of pearson loss (pytorch only)')
    parser.add_argument('--sf', type=str, default=None,
                        help='model to start with (pytorch only)')
    parser.add_argument('--input_data_type', type=str, default=None,
                    help='type of data input to the autoencoder')                    
    parser.add_argument('--output_data_type', type=str, default=None,
                    help='type of data input to the autoencoder')
    parser.add_argument('--config_file', type=str, default=None,
                    help='config file name')   
    args = parser.parse_args()

    config_file=args.config_file
    config_file = config_file.split('.py')[0]

    config_module=importlib.import_module(config_file)

    assert isinstance(config_module,types.ModuleType), f"The config_module has to be a module type, not {type(config_module)}"


    config_vars_defaults={"num_of_trainings":config_module.CONFIG_13,
            "num_of_copies":config_module.CONFIG_52,
            "auto_dim":config_module.CONFIG_79,
            }

    # Update the default values of the corresponding arguments
    for arg_name, default_value in config_vars_defaults.items():
        parser.set_defaults(**{arg_name: default_value})

    args = parser.parse_args()
    
    print("\n--------------------------------------------------------------------")
    print("starting autoencoder training \n")
    # used to process additional arguments
    additional_argument_list = {}
    if not args.output_file is None:
        additional_argument_list['filename_to_save_network'] = args.output_file

    if not args.lr_m is None: # lr_m = learning rate and momentum
        temp_lr = float(args.lr_m.strip().split(',')[0])
        temp_momentum = float(args.lr_m.strip().split(',')[1])
        additional_argument_list['network_parameters'] = [temp_lr, temp_momentum, 0, True, config_module.CONFIG_4[4]]

    if not args.batch_size is None:
        additional_argument_list['batch_size'] = args.batch_size

    assert args.data_folder is not None, "Please provide a path to the data folder"
    
    # the 'fraction_of_data_to_be_saved' is used to select a subset of the input data in the 'save_into_file function' in the autoencoders.py function
    fraction_of_data_to_be_saved = args.fraction_of_data_to_be_saved

    if args.input_data_type is None:
        input_data_type = config_module.CONFIG_48
    else: 
        input_data_type = args.input_data_type 
   
    if args.output_data_type is None:
        output_data_type = config_module.CONFIG_76
    else: 
        output_data_type = args.output_data_type

    # getting training data
    # if in_data is provided, then execute the 'if' statement. Otherwise, the 'else' statement runs to 
    # find the intput and output data.
    if not args.in_data is None:
        data_set = np.load(args.in_data)
        if args.out_data is None:
            output_data_set = data_set
        else:
            output_data_set = np.load(args.out_data)

    else:
        # run the following function if data not provided.
        # The function is within this module itself.
        data_folders = args.data_folder 
        print("folder with training data:")
        print(data_folders)

        # returns input data (trajectory configs) and output data (aligned configs)
        # where the COM has been removed
        # obtains data from .npy files - these files contain coordinates according
        # to the atoms for ANN training (typically, CONFIG_62[1])
        data_set, output_data_set = get_data_from_folder(
                data_folders,
                input_data_type,
                output_data_type,
                training_interval = args.training_interval,
                config_file = config_file)
    assert (len(data_set) == len(output_data_set))
    
    use_representative_points_for_training = config_module.CONFIG_58
    if use_representative_points_for_training:
        data_set, output_data_set = Sutils.select_representative_points(data_set,
                                                                        output_data_set,
                                                                        config_file=config_file)
    
        print(f'input data set size (number of configurations): {len(data_set)} \n')
        print(f'output data set size (number of configurations): {len(output_data_set)} \n')
    
    molecule_type=Sutils.create_subclass_instance_using_name(config_module.CONFIG_30)
    
    # only apply data augmentation if the input are cartesian coordinates and input data 
    # was NOT supplied.
    # There are different data augmentation procedures for molecules in bulk
    # and adsorbed molecules
    if input_data_type == 'Cartesian' and args.in_data is None:
        print('\napplying data augmentation to input data...')

        # apply data augmentation procedure based on whether it is a bulk simulation
        # or simulation on surface

        # bulk
        if config_module.CONFIG_83 == False:
            print('applying data augmentation procedure for molecule in bulk ...')
            data_set, output_data_set = molecule_type.data_augmentation(
                    data_set,
                    output_data_set,
                    args.num_of_copies,
                    is_output_reconstructed_Cartesian=(output_data_type == 'Cartesian'))
        # surface 
        elif config_module.CONFIG_83 == True:
            print('applying data augmentation procedure for adsorbed molecule ...')
            data_set, output_data_set = molecule_type.data_augmentation(
                    data_set,
                    output_data_set,
                    args.num_of_copies,
                    is_output_reconstructed_Cartesian=(output_data_type == 'Cartesian'))
        else:
            print("Please define CONFIG_83 in the config file")
    
    else:
        print("data augmentation not applied")

    #breakpoint() # check the input and output data set sizes 

    scaling_factor_for_expected_output = config_module.CONFIG_75  # TODO: is this useful?
    # execute 'if' statement, if the scaling factor is not 'None'
    if not scaling_factor_for_expected_output is None:
        print("expected output is weighted by %s" %
              str(scaling_factor_for_expected_output))
        output_data_set = np.dot(output_data_set,
                np.diag(scaling_factor_for_expected_output))

    # node_num default is None
    if args.node_num is None:
        temp_node_num = config_module.CONFIG_3[:]       # deep copy list
    else:
        temp_node_num = [int(item) for item in args.node_num.split(',')]
   
    #breakpoint() # break before training stats
    # typically, auto_dim = 'True' b/c config_module.CONFIG_79 = 'True' in config.py
    if args.auto_dim == 'True':
        temp_node_num[0], temp_node_num[-1] = data_set.shape[1], output_data_set.shape[1]
        print(f'The input and output dimensions of the autoencoder are being calculated automatically.' + '\n'
              + f'The input layer dimension is {temp_node_num[0]} and output layer dimension is {temp_node_num[-1]}.')
    additional_argument_list['node_num'] = temp_node_num
    
    # auto_scale default is 'False'
    if args.auto_scale:
        auto_scaling_factor = np.max(np.abs(data_set)).astype(np.float)
        print("auto_scaling_factor = %f" % auto_scaling_factor)
        data_set /= auto_scaling_factor
        output_data_set /= (np.max(np.abs(output_data_set)).astype(np.float))
        assert np.max(np.abs(data_set)) == 1.0 and np.max(
            np.abs(output_data_set)) == 1.0

    print("min/max of output = %f, %f, min/max of input = %f, %f" % (np.min(output_data_set), np.max(output_data_set),
                                                                     np.min(data_set), np.max(data_set)))

    if not args.save_to_data_files is None:
        args.save_to_data_files = args.save_to_data_files.split(',')
        args.save_to_data_files = [item.strip() for item in args.save_to_data_files]

    # create a list of 'autoencoder_Keras' objects -- each autoencoder will be trained to find the model with best FVE
    if config_module.CONFIG_45 == 'keras':
        print('\ncreating autoencoder_Keras objects')
        temp_network_list = [autoencoder_Keras(index=args.index,
                                               data_set_for_training=data_set,
                                               output_data_set=output_data_set,
                                               data_files=args.save_to_data_files,
                                               config_file=config_file,
                                               dir_path=args.data_folder,
                                               **additional_argument_list
                                               ) for _ in range(args.num_of_trainings)]
    elif config_module.CONFIG_45 == 'pytorch':
        additional_argument_list['rec_loss_type'] = args.rec_loss_type
        additional_argument_list['start_from'] = args.sf
        additional_argument_list['rec_weight'] = args.rec_weight
        additional_argument_list['autocorr_weight'] = args.autocorr_weight
        additional_argument_list['pearson_weight'] = args.pearson_weight
        temp_network_list = [autoencoder_torch(index=args.index,
                                               data_set_for_training=data_set,
                                               output_data_set=output_data_set,
                                               data_files=args.save_to_data_files,
                                               config_file=config_file,
                                               dir_path=args.data_folder,
                                               **additional_argument_list
                                               ) for _ in range(args.num_of_trainings)]
    else:
        raise Exception('this training backend not implemented')

    # train multiple networks: the number if networks is "args.num_of_trainings". 
    for train_id in range(0,args.num_of_trainings):
        temp_network_list[train_id].train(lag_time=args.lag_time,training_id=train_id+1)

    # finding the best network from the trained networks
    if len(temp_network_list) == 1:
        best_network = temp_network_list[0]
        # if np.all(np.isnan(best_network.get_PCs())):
        #     best_network = None
    else:
        temp_FVE_list = [item.get_fraction_of_variance_explained(args.lag_time)
                         for item in temp_network_list]
        max_FVE = np.max(temp_FVE_list)
        print('temp_FVE_list = %s, max_FVE = %f' % (str(temp_FVE_list), max_FVE))
        best_network = temp_network_list[temp_FVE_list.index(max_FVE)]
        assert (isinstance(best_network, autoencoder))
        assert (best_network.get_fraction_of_variance_explained(args.lag_time) == max_FVE)

    # save input/output data into .npy files (if flag was selected)
    # write out autoencoder weights and biases into .pkl file
    best_network.save_into_file(fraction_of_data_to_be_saved=fraction_of_data_to_be_saved)
    # this line is used to locate file name of neural network
    print("\n")
    print("excited! this is the name of best network: \n %s" %
            best_network._filename_to_save_network)

# the main() function will run if the current python file is being run directly
# and not imported (i.e., )
if __name__ == '__main__':
    main()
