import subprocess
import os
import sys
import glob

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import cm
from sklearn.neighbors import RadiusNeighborsRegressor
from numpy.testing import assert_almost_equal
import MDAnalysis as mda
import pdb
from IPython.core.debugger import set_trace
import types
import importlib


from src.cluster_management import cluster_management
from src.autoencoders import autoencoder, autoencoder_Keras
from src.molecule_spec_sutils import (
        Sutils,
        Trp_cage, Trp_cage_graphene,
        Alanine_dipeptide, Alanine_dipeptide_on_graphene,
        Lk_alpha_14, Lk_alpha_14_on_silica, Hydrophobic_polymer)
from src.coordinates_data_files_list import coordinates_data_files_list
from src.helper_func import Helper_func

"""
note that all configurations for a class should be in function __init__(),
and take configuration parameters from config.py
"""

class plotting(object):
    """
    this class implements different plottings
    """

    def __init__(self, config_file=None):

        assert config_module is not None, "Please provide a file(module) name for config module"

        self._molecule_type = config_module.CONFIG_30
        self._data_set = []
        self._CVs = []
        self._CalphaRMSD = []
        self._HelixRMSD = []
        self._endToEndDistance = []
        self._molecularChirality = []
        self._Zcoord = []
        self._config_file=config_file
    
    def plot_CVs_for_a_single_autoencoder(self,
                                          network: autoencoder_Keras,
                                          list_of_dir_of_data,
                                          ref_pdb='resources/trp_cage_gra.gro',
                                          out_file='cvs.png',
                                          title=None,
                                          dir_of_umbrella_runs=None):
        """
        Plot the CVs in the intrisic manifold, colored by physical order parameters
        """
        # Get coordinates
        my_coor_data_obj = coordinates_data_files_list(
            list_of_dir_of_coor_data_files=list_of_dir_of_data)
        coor_data_obj_input = my_coor_data_obj.create_sub_coor_data_files_list_using_filter_conditional(
            lambda x: not 'aligned' in x)
        scaling_factor = self._config_module.CONFIG_49
        data_set = coor_data_obj_input.get_coor_data(scaling_factor)
        data_set = Trp_cage_graphene.remove_translation(data_set)

        # predict CVs from input data
        CVs = network.get_PCs(data_set)

        # get physical order parameters
        ref = mda.Universe(ref_pdb)
        u = mda.Universe(
            ref_pdb, coor_data_obj_input.get_list_of_corresponding_pdb_dcd())

        # C alpha RMSD
        ca = u.select_atoms('name CA')
        Crmsd = mda.analysis.rms.RMSD(u, ref, select='name CA')
        Crmsd.run()
        rmsd = Crmsd.rmsd[:, 2]

        # end to end distance
        d1_20 = [np.linalg.norm(ts.positions[1] - ts.positions[293])
                 for ts in u.trajectory]

        # molecular chirality
        index_for_dihedral = list(u.select_atoms(
            'name CA').indices[[0, 8, 13, 19]])
        chirality = [np.sin(Sutils.dihedral2(ts.positions[index_for_dihedral, :]))
                     for ts in u.trajectory]

        # z cordinate of center of mass of backbone atoms, relative to graphene sheet
        z = np.array([ca.center_of_mass()[2]-45.09 for _ in u.trajectory])

        # do the plotting
        plt.style.use('ggplot')
        cmap = plt.get_cmap('gist_rainbow')

        txt_files = glob.glob(os.path.join(dir_of_umbrella_runs, '*.txt'))
        umbrella = np.array([f.split('/')[-1].split(']')[-2].split('[')
                            [-1].split(',') for f in txt_files], dtype=float)

        # first subplot colored by c alpha rmsd
        plt.subplot(141)

        plt.scatter(CVs[:, 0], CVs[:, 1], s=8, c=cmap(rmsd_norm(rmsd)))
        if dir_of_umbrella_runs is not None:
            plt.scatter(umbrella[:, 0], umbrella[:, 1], marker='x', c='k')
        cbar = plt.colorbar(cm.ScalarMappable(
            norm=rmsd_norm, cmap='gist_rainbow'), ticks=ca_ticks)
        cbar.ax.set_yticklabels(ca_ticks)
        cbar.ax.tick_params(labelsize=16)
        plt.title('$C_{\\alpha}$ RMSD / $\AA$', fontsize=18)
        plt.xticks(fontsize=16, rotation=45)
        plt.yticks(fontsize=16, rotation=45)
        plt.xlabel('$\\xi_1$', fontsize=18)
        plt.ylabel('$\\xi_2$', fontsize=18)

        # second subplot colored by end to end distance
        plt.subplot(142)

        plt.scatter(CVs[:, 0], CVs[:, 1], s=8, c=cmap(dist_norm(d1_20)))
        if dir_of_umbrella_runs is not None:
            plt.scatter(umbrella[:, 0], umbrella[:, 1], marker='x', c='k')
        cbar = plt.colorbar(cm.ScalarMappable(
            norm=dist_norm, cmap='gist_rainbow'), ticks=dist_ticks)
        cbar.ax.set_yticklabels(dist_ticks)
        cbar.ax.tick_params(labelsize=16)
        plt.title('end-to-end distance \n $d_{1,20}$ / $\AA$', fontsize=18)
        plt.xticks(fontsize=16, rotation=45)
        plt.yticks(fontsize=16, rotation=45)
        plt.xlabel('$\\xi_1$', fontsize=18)
        plt.ylabel('$\\xi_2$', fontsize=18)

        # third subplot colored by molecular chirality
        plt.subplot(143)

        plt.scatter(CVs[:, 0], CVs[:, 1], s=8, c=cmap(chir_norm(chirality)))
        if dir_of_umbrella_runs is not None:
            plt.scatter(umbrella[:, 0], umbrella[:, 1], marker='x', c='k')
        cbar = plt.colorbar(cm.ScalarMappable(
            norm=chir_norm, cmap='gist_rainbow'), ticks=chir_ticks)
        cbar.ax.set_yticklabels(chir_ticks)
        cbar.ax.tick_params(labelsize=16)
        plt.title(
            'molecular chirality \n sin$\\theta_{1,9,14,20}$', fontsize=18)
        plt.xticks(fontsize=16, rotation=45)
        plt.yticks(fontsize=16, rotation=45)
        plt.xlabel('$\\xi_1$', fontsize=18)
        plt.ylabel('$\\xi_2$', fontsize=18)

        # fourth subplot colored by z
        plt.subplot(144)

        plt.scatter(CVs[:, 0], CVs[:, 1], s=8, c=cmap(znorm(z)))
        if dir_of_umbrella_runs is not None:
            plt.scatter(umbrella[:, 0], umbrella[:, 1], marker='x', c='k')
        cbar = plt.colorbar(cm.ScalarMappable(norm=znorm, cmap='gist_rainbow'))
        cbar.ax.set_yticklabels(z_ticks)
        cbar.ax.tick_params(labelsize=16)
        plt.title('Z coordinate of COM / $\AA$', fontsize=18)
        plt.xticks(fontsize=16, rotation=45)
        plt.yticks(fontsize=16, rotation=45)
        plt.xlabel('$\\xi_1$', fontsize=18)
        plt.ylabel('$\\xi_2$', fontsize=18)

        plt.tight_layout()
        print(f"Saving plot into {out_file}")
        plt.savefig(out_file)

    def load_data(self, num_rounds, ref_pdb='resources/trp_cage_gra.gro'):
        for data_ in [self._data_set, self._CVs, self._CalphaRMSD, self._HelixRMSD,
                self._endToEndDistance, self._molecularChirality, self._Zcoord]:
            assert(len(data_) == 0)

        ref = mda.Universe(ref_pdb)

        # Get coordinates
 
        my_coor_data_obj = coordinates_data_files_list(
            list_of_dir_of_coor_data_files=[f'target/Trp_cage_graphene/network_{round_num}/' for round_num in range(1,num_rounds+1)])
        coor_data_obj_input = my_coor_data_obj.create_sub_coor_data_files_list_using_filter_conditional(
            lambda x: not 'aligned' in x)
        scaling_factor = self._config_module.CONFIG_49
        self._data_set.append(
            coor_data_obj_input.get_coor_data(scaling_factor))
        self._data_set[0] = Trp_cage_graphene.remove_translation(
            self._data_set[0])

        # get physical order parameters
        u = mda.Universe(
            ref_pdb, coor_data_obj_input.get_list_of_corresponding_pdb_dcd())

        # C alpha RMSD
        Crmsd = mda.analysis.rms.RMSD(u, ref, select='name CA')
        Crmsd.run()
        self._CalphaRMSD.append(Crmsd.rmsd[:, 2])

        # N-terminal helix rmsd
        Hrmsd = mda.analysis.rms.RMSD(u, ref, select='name CA and resid 2:8')
        Hrmsd.run()
        self._HelixRMSD.append(Hrmsd.rmsd[:, 2])

        # end to end distance
        self._endToEndDistance.append(np.array([np.linalg.norm(ts.positions[1] - ts.positions[293])
                                                for ts in u.trajectory]))

        # molecular chirality
        index_for_dihedral = list(u.select_atoms(
            'name CA').indices[[0, 8, 13, 19]])
        self._molecularChirality.append(np.array([np.sin(Sutils.dihedral2(ts.positions[index_for_dihedral, :]))
                                                  for ts in u.trajectory]))

        # z cordinate of center of mass of backbone atoms, relative to graphene sheet
        b = u.select_atoms('backbone')
        self._Zcoord.append(
            np.array([b.center_of_mass()[2]-45.09 for _ in u.trajectory]))

        for i in range(num_rounds):
            m = autoencoder_Keras.load_from_pkl_file(
                f'target/Trp_cage_graphene/trained_network_{i+1}.pkl')
            training_data = np.concatenate([d for d in self._data_set])
            self._CVs.append(m.get_PCs(training_data))

            my_coor_data_obj = coordinates_data_files_list(
                list_of_dir_of_coor_data_files=[f'target/Trp_cage_graphene/network_{i+1}'])
            coor_data_obj_input = my_coor_data_obj.create_sub_coor_data_files_list_using_filter_conditional(
                lambda x: not 'aligned' in x)
            scaling_factor = self._config_module.CONFIG_49
    
            self._data_set.append(
                coor_data_obj_input.get_coor_data(scaling_factor))
            self._data_set[i+1] = Trp_cage_graphene.remove_translation(
                self._data_set[i+1])

            # get physical order parameters
            u = mda.Universe(
                ref_pdb, coor_data_obj_input.get_list_of_corresponding_pdb_dcd())

            # C alpha RMSD
            Crmsd = mda.analysis.rms.RMSD(u, ref, select='name CA')
            Crmsd.run()
            self._CalphaRMSD.append(Crmsd.rmsd[:, 2])

            # N-terminal helix rmsd
            Hrmsd = mda.analysis.rms.RMSD(
                u, ref, select='name CA and resid 2:8')
            Hrmsd.run()
            self._HelixRMSD.append(Hrmsd.rmsd[:, 2])

            # end to end distance
            self._endToEndDistance.append(np.array([np.linalg.norm(ts.positions[1] - ts.positions[293])
                                                    for ts in u.trajectory]))

            # molecular chirality
            index_for_dihedral = list(u.select_atoms(
                'name CA').indices[[0, 8, 13, 19]])
            self._molecularChirality.append(np.array([np.sin(Sutils.dihedral2(ts.positions[index_for_dihedral, :]))
                                                      for ts in u.trajectory]))

            # z cordinate of center of mass of backbone atoms, relative to graphene sheet
            b = u.select_atoms('backbone')
            self._Zcoord.append(
                np.array([b.center_of_mass()[2]-45.09 for _ in u.trajectory]))

    def plot_explored_rmsd_space(self):
        plt.style.use('ggplot')
        for data_ in [self._data_set, self._CVs, self._CalphaRMSD, self._HelixRMSD, self._endToEndDistance, self._molecularChirality, self._Zcoord]:
            assert(len(data_) > 0)

        cumul_ca = np.array([])
        cumul_hel = np.array([])

        for i in range(len(self._CalphaRMSD)):
            # Plot exploration of conformational space
            cumul_ca = np.concatenate((cumul_ca, self._CalphaRMSD[i]))
            cumul_hel = np.concatenate((cumul_hel, self._HelixRMSD[i]))

            plt.figure()
            plt.scatter(cumul_ca, cumul_hel, c='r', s=1)
            plt.xlim([0, 16])
            plt.ylim([0, 5])
            plt.xlabel('$C_{\\alpha}$ RMSD / $\AA$', fontsize=14)
            plt.ylabel('helix RMSD / $\AA$', fontsize=14)
            plt.yticks([0, 1, 2, 3, 4, 5])
            plt.xticks([2, 4, 6, 8, 10, 12, 14, 16])

            if i == 0:
                plt.title('Initial unbiased simulation data')
            else:
                plt.title(f'Round {i}')
            plt.savefig(f'RMSD_round_{i}.png')

    def plot_CVs_Trp_cage_graphene(self):
        """
        Plot the CVs in the intrisic manifold, colored by physical order parameters
        """
        plt.style.use('ggplot')
        for data_ in [self._data_set, self._CVs, self._CalphaRMSD, self._HelixRMSD, self._endToEndDistance, self._molecularChirality, self._Zcoord]:
            assert(len(data_) > 0)

        cmap = plt.get_cmap('gist_rainbow')

        CVs = np.array([])
        Crmsd = np.array([])
        Dist = np.array([])
        chirality = np.array([])
        z = np.array([])

        ca_ticks = np.arange(0, 17, 2)  # tick mark locations for colorbar
        dist_ticks = np.arange(0, 60, 10)
        chir_ticks = np.round(np.arange(-0.75, 1.1, 0.25), 2)
        z_ticks = np.arange(0, 16, 2)

        for i in range(len(self._CalphaRMSD)-1):
            CVs = self._CVs[i]
            Crmsd = np.concatenate((Crmsd, self._CalphaRMSD[i]))
            Dist = np.concatenate((Dist, self._endToEndDistance[i]))
            chirality = np.concatenate(
                (chirality, self._molecularChirality[i]))
            z = np.concatenate((z, self._Zcoord[i]))

            plt.subplots(1, 4, figsize=(24, 6))

            plt.suptitle(f'Round {i+1}', fontsize=18)

            # normalize order params for color bar
            rmsd_norm = plt.Normalize(np.min(Crmsd), np.max(Crmsd))
            dist_norm = plt.Normalize(np.min(Dist), np.max(Dist))
            chir_norm = plt.Normalize(np.min(chirality), np.max(chirality))
            znorm = plt.Normalize(np.min(z), np.max(z))

            # load centers of umbrella sampling runs
            txt_files = glob.glob(os.path.join(
                f'target/Trp_cage_graphene/network_{i+1}', '*.txt'))
            umbrella = np.array([f.split('/')[-1].split(']')[-2].split('[')
                                [-1].split(',') for f in txt_files], dtype=float)

            # first subplot colored by c alpha rmsd
            plt.subplot(141)

            plt.scatter(CVs[:, 0], CVs[:, 1], s=8, c=cmap(rmsd_norm(Crmsd)))
            plt.scatter(umbrella[:, 0], umbrella[:, 1], marker='x', c='k')
            cbar = plt.colorbar(cm.ScalarMappable(
                norm=rmsd_norm, cmap='gist_rainbow'), ticks=ca_ticks)
            cbar.ax.set_yticklabels(ca_ticks)
            cbar.ax.tick_params(labelsize=16)
            plt.title(label='$C_{\\alpha}$ RMSD / $\AA$', fontsize=18)
            plt.xticks(fontsize=16, rotation=45)
            plt.yticks(fontsize=16, rotation=45)
            plt.xlabel('$\\xi_1$', fontsize=18)
            plt.ylabel('$\\xi_2$', fontsize=18)

            # second subplot colored by end to end distance
            plt.subplot(142)

            plt.scatter(CVs[:, 0], CVs[:, 1], s=8, c=cmap(dist_norm(Dist)))
            plt.scatter(umbrella[:, 0], umbrella[:, 1], marker='x', c='k')
            cbar = plt.colorbar(cm.ScalarMappable(
                norm=dist_norm, cmap='gist_rainbow'), ticks=dist_ticks)
            cbar.ax.set_yticklabels(dist_ticks)
            cbar.ax.tick_params(labelsize=16)
            plt.title(
                label='end-to-end distance \n $d_{1,20}$ / $\AA$', fontsize=18)
            plt.xticks(fontsize=16, rotation=45)
            plt.yticks(fontsize=16, rotation=45)
            plt.xlabel('$\\xi_1$', fontsize=18)
            plt.ylabel('$\\xi_2$', fontsize=18)

            # third subplot colored by molecular chirality
            plt.subplot(143)

            plt.scatter(CVs[:, 0], CVs[:, 1], s=8,
                        c=cmap(chir_norm(chirality)))
            plt.scatter(umbrella[:, 0], umbrella[:, 1], marker='x', c='k')
            cbar = plt.colorbar(cm.ScalarMappable(
                norm=chir_norm, cmap='gist_rainbow'), ticks=chir_ticks)
            cbar.ax.set_yticklabels(chir_ticks)
            cbar.ax.tick_params(labelsize=16)
            plt.title(
                label='molecular chirality \n sin$\\theta_{1,9,14,20}$', fontsize=18)
            plt.xticks(fontsize=16, rotation=45)
            plt.yticks(fontsize=16, rotation=45)
            plt.xlabel('$\\xi_1$', fontsize=18)
            plt.ylabel('$\\xi_2$', fontsize=18)

            # fourth subplot colored by z
            plt.subplot(144)

            plt.scatter(CVs[:, 0], CVs[:, 1], s=8, c=cmap(znorm(z)))
            plt.scatter(umbrella[:, 0], umbrella[:, 1], marker='x', c='k')
            cbar = plt.colorbar(cm.ScalarMappable(
                norm=znorm, cmap='gist_rainbow'), ticks=z_ticks)
            cbar.ax.set_yticklabels(z_ticks)
            cbar.ax.tick_params(labelsize=16)
            plt.title(label='Z coordinate of COM / $\AA$', fontsize=18)
            plt.xticks(fontsize=16, rotation=45)
            plt.yticks(fontsize=16, rotation=45)
            plt.xlabel('$\\xi_1$', fontsize=18)
            plt.ylabel('$\\xi_2$', fontsize=18)

            plt.tight_layout()

            print(f"Saving plot into round_{i+1}.png")
            plt.savefig(f"round_{i+1}.png")

    @staticmethod
    def plot_fve_L_method(fve, CV_min, CV_max, fig, ax):
        temp_fve = np.array(fve).flatten()
        temp_fve = temp_fve.reshape(
            CV_max - CV_min, temp_fve.shape[0] / (CV_max - CV_min))
        evaluation_values = np.mean(temp_fve, axis=-1)
        optimal_num, x_data, y_data_left, y_data_right = Sutils.L_method(
            evaluation_values, list(range(CV_min, CV_max + 1)))
        x_data = [_ - CV_min for _ in x_data]
        ax.plot(x_data, y_data_left)
        ax.plot(x_data, y_data_right)
        ax.scatter(list(range(CV_max - CV_min + 1)), evaluation_values)
        df = pd.DataFrame(temp_fve.T)
        sns.boxplot(df, ax=ax)
        ax.set_xticklabels(list(range(CV_min, CV_max + 1)))
        ax.set_ylim([evaluation_values.min() - 0.1,
                    evaluation_values.max() + 0.1])
        ax.set_xlabel('num of CVs')
        ax.set_ylabel('FVE')
        return fig, ax

    def plotting_with_coloring_option(self, plotting_space,
                                      fig_object,
                                      axis_object,
                                      network=None,
                                      input_data_for_plotting=None,   # input could be cossin or Cartesian
                                      color_option='other',
                                      other_coloring=None,
                                      contain_title=True,
                                      title=None,
                                      axis_ranges=None,
                                      contain_colorbar=True,
                                      colorbar_label=None,
                                      # smooth the coloring values for data points using RadiusNeighborsRegressor()
                                      smoothing_using_RNR=False,
                                      variance_using_RNR=False,  # get variance of coloring values over space using RNR
                                      smoothing_radius=0.1,
                                      enable_mousing_clicking_event=False,
                                      related_coor_list_obj=None,
                                      saving_snapshot_mode='single_point'
                                      ):
        """
        by default, we are using training data, and we also allow external data input
        :param related_coor_list_obj,  this must be specified when enable_mousing_clicking_event == True
        """
        if enable_mousing_clicking_event and related_coor_list_obj is None:
            raise Exception('related_coor_list_obj not defined!')

        if network is None:
            network = self._network
        if title is None:
            title = "plotting in %s, coloring with %s" % (
                plotting_space, color_option)  # default title
        if input_data_for_plotting is None:
            input_data = self._network._data_set
        else:
            input_data = input_data_for_plotting

        if plotting_space == "PC":
            PCs_to_plot = network.get_PCs(input_data=input_data)
            (x, y) = ([item[0] for item in PCs_to_plot], [item[1]
                                                          for item in PCs_to_plot])
            labels = ["PC1", "PC2"]
        else:
            raise Exception('plotting_space not defined!')

        # coloring
        if color_option == 'step':
            coloring = list(range(len(x)))
        elif color_option == 'other':
            assert (len(other_coloring) == len(
                x)), (len(other_coloring), len(x))
            coloring = other_coloring
            if smoothing_using_RNR:    # smooth coloring using RNR
                r_neigh = RadiusNeighborsRegressor(
                    radius=smoothing_radius, weights='uniform')
                temp_coors = [list(item) for item in zip(x, y)]
                r_neigh.fit(temp_coors, coloring)
                coloring = r_neigh.predict(temp_coors)
            elif variance_using_RNR:  # get variance of the coloring values over space, using RNR
                r_neigh = RadiusNeighborsRegressor(
                    radius=smoothing_radius, weights='uniform')
                temp_coors = [list(item) for item in zip(x, y)]
                r_neigh.fit(temp_coors, coloring)
                coloring_mean = r_neigh.predict(temp_coors)
                r_neigh.fit(temp_coors, np.multiply(
                    np.array(coloring), np.array(coloring)))
                coloring_square_mean = r_neigh.predict(temp_coors)
                coloring = coloring_square_mean - \
                    np.multiply(coloring_mean, coloring_mean)
        else:
            raise Exception('color_option not defined!')

        im = axis_object.scatter(
            x, y, s=4, c=coloring, cmap='gist_rainbow', picker=True)
        axis_object.set_xlabel(labels[0])
        axis_object.set_ylabel(labels[1])
        if contain_title:
            axis_object.set_title(title)

        if not axis_ranges is None:
            axis_object.set_xlim(axis_ranges[0])
            axis_object.set_ylim(axis_ranges[1])

        if contain_colorbar:
            temp_colorbar = fig_object.colorbar(im, ax=axis_object)
            if not colorbar_label is None:
                temp_colorbar.set_label(str(colorbar_label))

        # mouse clicking event
        if enable_mousing_clicking_event:
            folder_to_store_these_frames = 'temp_pdb'
            if not os.path.exists(folder_to_store_these_frames):
                subprocess.check_output(
                    ['mkdir', folder_to_store_these_frames])

            # should calculate step_interval
            total_num_of_lines_in_coor_files = sum(
                related_coor_list_obj.get_list_of_line_num_of_coor_data_file())
            step_interval = int(
                total_num_of_lines_in_coor_files / len(input_data))

            if saving_snapshot_mode == 'multiple_points':
                # TODO: find better coordinates
                axis_object.text(-1.2, -1.2, 'save_frames',
                                 picker=True, fontsize=12)

                global temp_list_of_coor_index   # TODO: use better way instead of global variable
                temp_list_of_coor_index = []

                def onclick(event):
                    global temp_list_of_coor_index
                    if isinstance(event.artist, matplotlib.text.Text):
                        if event.artist.get_text() == 'save_frames':
                            print(temp_list_of_coor_index)
                            related_coor_list_obj.write_pdb_frames_into_file_with_list_of_coor_index(temp_list_of_coor_index,
                                                                                                     folder_to_store_these_frames + '/temp_frames.pdb')  # TODO: better naming

                            temp_list_of_coor_index = []  # output pdb file and clean up
                            print('done saving frames!')
                    elif isinstance(event.artist, matplotlib.collections.PathCollection):
                        ind_list = list(event.ind)
                        print('onclick:')
                        # should include step_interval
                        temp_list_of_coor_index += [item *
                                                    step_interval for item in ind_list]

                        for item in ind_list:
                            print(item, x[item], y[item])
                    return

            elif saving_snapshot_mode == 'single_point':
                global temp_global_index_click
                temp_global_index_click = 0

                def onclick(event):
                    global temp_global_index_click
                    if isinstance(event.artist, matplotlib.collections.PathCollection):
                        ind_list = list(event.ind)
                        print('onclick:')
                        for item in ind_list:
                            print(item, x[item], y[item])

                        # should include step_interval
                        temp_ind_list = [
                            item * step_interval for item in ind_list]
                        average_x = sum([x[item]
                                        for item in ind_list]) / len(ind_list)
                        average_y = sum([y[item]
                                        for item in ind_list]) / len(ind_list)
                        # notation on the graph
                        axis_object.scatter(
                            [average_x], [average_y], s=50, marker='s')
                        axis_object.text(
                            average_x, average_y, '%d' % temp_global_index_click, picker=False, fontsize=15)
                        out_file_name = folder_to_store_these_frames + '/%02d_temp_frames_[%f,%f].pdb' % \
                            (temp_global_index_click, average_x, average_y)

                        temp_global_index_click += 1
                        related_coor_list_obj.write_pdb_frames_into_file_with_list_of_coor_index(temp_ind_list,
                                                                                                 out_file_name=out_file_name)
                        # need to verify PCs generated from this output pdb file are consistent from those in the list selected
                        molecule_type.generate_coordinates_from_pdb_files(
                            path_for_pdb=out_file_name)
                        if config_module.CONFIG_48 == "cossin":
                            temp_input_data = molecule_type.get_many_cossin_from_coordinates_in_list_of_files(
                                list_of_files=[out_file_name.replace('.pdb', '_coordinates.npy')])
                        elif config_module.CONFIG_48 == "Cartesian" or 'pairwise_distance':
                            scaling_factor = config_module.CONFIG_49
                            temp_input_data = np.load(out_file_name.replace(
                                '.pdb', '_coordinates.npy')) / scaling_factor
                            temp_input_data = Sutils.remove_translation(
                                temp_input_data)
                        else:
                            raise Exception("input data type error")

                        PCs_of_points_selected = network.get_PCs(
                            input_data=temp_input_data)
                        assert_almost_equal(PCs_of_points_selected, np.array(
                            [[x[item], y[item]] for item in ind_list]), decimal=4)

                    return
            else:
                raise Exception('saving_snapshot_mode error')

            fig_object.canvas.mpl_connect('pick_event', onclick)

        return fig_object, axis_object, im

    def density_plotting(self, fig_object, axis_object,
                         network=None,
                         data_for_plotting=None,
                         n_levels=40
                         ):
        if network is None:
            network = self._network
        temp_data = self._network._data_set if data_for_plotting is None else data_for_plotting

        x = [item[0] for item in network.get_PCs(temp_data)]
        y = [item[1] for item in network.get_PCs(temp_data)]

        df = pd.DataFrame({'x': x, 'y': y})
        sns.kdeplot(df.x, df.y, ax=axis_object, n_levels=n_levels)

        return fig_object, axis_object

    @staticmethod
    def plotting_potential_centers(fig_object, axis_object,
                                   list_of_coor_data_files, marker='x'):
        potential_centers = [single_biased_simulation_data(
            None, item)._potential_center for item in list_of_coor_data_files]
        [x, y] = list(zip(*potential_centers))

        axis_object.scatter(x, y, marker=marker)
        return fig_object, axis_object

    def equilibration_check(self, coor_file_folder,
                            scaling_factor, num_of_splits, save_fig=True,
                            starting_index_of_last_few_frames=0
                            ):
        """this function checks equilibration by plotting each individual runs in PC space, colored with 'step',
        note: inputs should be Cartesian coordinates, the case with input using cossin is not implemented
        """
        import scipy
        ks_stats_list = []
        temp_arrow_list = []
        potential_centers_list = []
        temp_arrow_start_list = []
        _1 = coordinates_data_files_list([coor_file_folder])
        for item in _1.get_list_of_coor_data_files():
            data = np.load(item)[
                starting_index_of_last_few_frames:] / scaling_factor
            data = Sutils.remove_translation(data)
            potential_centers_list.append(
                [float(item_1) for item_1 in item.split('_pc_[')[1].split(']')[0].split(',')])
            # do analysis using K-S test
            PCs = self._network.get_PCs(data)
            dim_of_PCs = PCs.shape[1]
            # in case that PCs cannot be splitted evenly
            PCs = PCs[:int(PCs.shape[0]) // num_of_splits * num_of_splits]
            samples_for_KS_testing = np.split(PCs, num_of_splits)
            ks_stats = max([
                sum(
                    [scipy.stats.ks_2samp(samples_for_KS_testing[xx][:, subindex], samples_for_KS_testing[yy][:, subindex])[0]
                        for subindex in range(dim_of_PCs)
                     ]) / float(dim_of_PCs)
                for xx in range(num_of_splits) for yy in range(xx + 1, num_of_splits)]
            )
            ks_stats_list.append(ks_stats)
            # plot arrow from center of first split to last split
            temp_arrow_start = np.average(samples_for_KS_testing[0], axis=0)
            temp_arrow_end = np.average(samples_for_KS_testing[-1], axis=0)
            temp_arrow = (temp_arrow_end - temp_arrow_start)
            assert (temp_arrow.shape[0] == 2), temp_arrow.shape[0]
            temp_arrow_list.append(temp_arrow)
            temp_arrow_start_list.append(temp_arrow_start)

            fig, ax = plt.subplots()
            self.plotting_with_coloring_option("PC", fig, ax, input_data_for_plotting=data, color_option='step',
                                               title=item.strip().split('/')[-1])
            ax.quiver([temp_arrow_start[0]], [temp_arrow_start[1]], [temp_arrow[0]], [temp_arrow[1]],
                      units="xy", scale=1)
            if save_fig:
                fig.savefig(ax.get_title() + '.png')

        # plotting K-S stats
        potential_centers_list = np.array(potential_centers_list)
        temp_arrow_list = np.array(temp_arrow_list)
        temp_arrow_start_list = np.array(temp_arrow_start_list)
        fig, ax = plt.subplots()
        im = ax.scatter(
            potential_centers_list[:, 0], potential_centers_list[:, 1],  c=ks_stats_list, cmap="Blues")
        col_bar = fig.colorbar(im, ax=ax)
        col_bar.set_label("KS value")
        for pc, arr_start in zip(potential_centers_list, temp_arrow_start_list):
            # connect potential center to starting point of arrow with dashed line
            ax.plot([pc[0], arr_start[0]], [
                    pc[1], arr_start[1]], linestyle='dotted')

        ax.quiver(temp_arrow_start_list[:, 0], temp_arrow_start_list[:, 1],
                  temp_arrow_list[:, 0], temp_arrow_list[:, 1],
                  units='xy', scale=1)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        fig.set_size_inches((10, 10))
        fig.savefig("temp_harmonic_centers_and_stats.png")

        return

class machine_independent_run(object):
    def __init__(self):
        return

    @staticmethod
    def run_commands(machine_to_run_simulations, commands, cuda, max_num_failed_jobs, ppn=1, max_time='00:30:00',config_file=None,dir_path=None,iteration_index=None):
        config_module=importlib.import_module(config_file)
        assert dir_path is not None, "Please provide a valid path for storing sge files"
        assert iteration_index is not None, "Please provide a valid iteration index"
        run_identifier=dir_path.split('/')[-1]
        sge_dir=f'{dir_path}/../../sge_files/{run_identifier}'
        if machine_to_run_simulations == 'cluster':
            cluster_management.create_sge_files_for_commands(
                    list_of_commands_to_run=commands,
                    ppn=ppn,
                    run_on_gpu=cuda,
                    max_time=max_time,
                    config_file=config_file,
                    folder_to_store_sge_files=sge_dir,
                    dir_path=dir_path,
                    iteration_index=iteration_index)
            cluster_management.monitor_status_and_submit_periodically(
                    num=config_module.CONFIG_14,
                    monitor_mode='normal',
                    num_of_running_jobs_when_allowed_to_stop=500,
                    folder_to_store_sge_files=sge_dir)  # should not loop forever
        elif machine_to_run_simulations == 'local':
            total_num_failed_jobs = Helper_func.run_multiple_jobs_on_local_machine(
                commands=commands,config_file=config_file,folder_to_store_sge_files=sge_dir)
            assert (total_num_failed_jobs < max_num_failed_jobs)
        else:
            raise Exception('machine type error')
        return


class iteration(object):
    def __init__(self, index,
                 network=None,  # if starting with existing network, assign value to "network"
                 config_file=None,
                 dir_path=None):
        self._index = index
        self._dir_path=dir_path
        self._network: autoencoder = network
        assert config_file is not None, "Please ensure that a config file is read into iteration() in run_mult_iteration()"
        assert dir_path is not None, "Please provide a valid data folder path"
        self._config_file=config_file
    
    @staticmethod
    def preprocessing(config_file=None,target_folder=None):
        """
        1. aligned structure
        2. generate coordinate files
        """
        config_module=importlib.import_module(config_file)
        assert isinstance(config_module,types.ModuleType), f"The config_module has to be of type module, not {type(config_module)}"
        
        molecule_type=Sutils.create_subclass_instance_using_name(config_module.CONFIG_30)

        
        print('\n')
        print('----------------------------------------------------------------')
        print(f'starting preprocessing of trajectory files')
        machine_to_run_simulations=config_module.CONFIG_24
        reference_suffix_list = config_module.CONFIG_63
        reference_configs = config_module.CONFIG_62
        atom_selection_list = config_module.CONFIG_64


        if config_module.CONFIG_48 == 'Cartesian':
            print(f"reference configs used for structural alignment:")
            print(*reference_configs, sep = '\n')
            print(f"atom selection for alignment: ")
            print(*atom_selection_list, sep = '\n')
            # print(f'reference suffix list: {reference_suffix_list}')

        assert (len(reference_configs) == len(reference_suffix_list)), (len(reference_configs), len(reference_suffix_list))

        num_of_reference_configs = len(reference_configs)
        # identifying which directory to place aligned files
        if not target_folder is None:
            temp_target_folder = target_folder
        else:
            raise Exception("target path not defined")
        
        # Below, alignment is done only if the input to the network is
        # Cartesian coordinates. Inputs of dihedral angles and pairwise distances
        # are internal coordinates and do not need alignment prior to being used
        # as input to the model.
        if config_module.CONFIG_48 == 'Cartesian':
            # check if files already exist
            traj_files = subprocess.check_output(
                    ['find', temp_target_folder, '-name', "*.pdb", '-o', '-name',
                        '*.dcd']).decode("utf-8").strip().split('\n')

            #print(f'traj files')
            #print(*traj_files, sep='\n')

            traj_files = [x for x in traj_files if not '_aligned' in x]
          
            # for systems w/ surfaces, only the files w/o water are used for alignment
            if config_module.CONFIG_83 == True:
                # use files w/o solvent for alignment 
                traj_files = [x for x in traj_files if '_rm_tmp' in x]

                # use files w/ graphene for alignment
                traj_files = [x for x in traj_files if not '_rm_gra' in x]
            
            print(f'traj files not aligned:')
            print(*traj_files, sep='\n')
            print('\n')
            
            # following line creates empty pdb files with the suffix aligned
            # -- it generates a separate file for each reference configuration
            output_pdb_files = [sample_traj[:-4] + '_aligned%s.pdb' % (reference_suffix_list[_1]) for sample_traj in traj_files for _1 in range(num_of_reference_configs)]
            # print(f'output pdb files:)
            # print(*output_pdb_files, sep ='\n')

            # only run structural alignment if some files do not exist
            if not all([os.path.exists(f) for f in output_pdb_files]):

                # provides the target folder with trajectories that need alignment
                # -- also specifies the reference configuration
                for _1 in range(num_of_reference_configs):
                    if reference_suffix_list[_1] == '':
                        #print('in the if statement')
                        # print(f'temp target folder: {temp_target_folder}')
                        temp_command_list = ['python', 'structural_alignment.py',
                                 temp_target_folder,
                                 '--ref', reference_configs[_1],
                                 '--atom_selection', atom_selection_list[_1],
                                 '--config_file', config_file]
                    else:
                        #print('in the else statement')
                        temp_command_list = ['python', 'structural_alignment.py',
                                temp_target_folder,
                                '--ref', reference_configs[_1],
                                '--suffix', reference_suffix_list[_1],
                                '--atom_selection', atom_selection_list[_1],
                                '--config_file', config_file]
                    subprocess.call(temp_command_list)
        #exit()
        #breakpoint()
    
        molecule_type.generate_coordinates_from_pdb_files(
                config_file=config_file,
                path_for_pdb=temp_target_folder)

        #breakpoint() # stop after structural alignment to save time
        return

    def train_network_and_save(self, training_interval=1):
        """num_of_trainings is the number of trainings that we are going to run, and
        then pick one that has the largest Fraction of Variance Explained (FVE),
        by doing this, we might avoid network with very poor quality
        """
        
        config_module = importlib.import_module(self._config_file)

        num_of_trainings = config_module.CONFIG_13
        autoencoder_filename = f"{self._dir_path}/trained_network_{self._index}.pkl"
        input_data_filename = f"{self._dir_path}/network_{self._index}_input_data.npy"
        output_data_filename = f"{self._dir_path}/network_{self._index}_output_data.npy"
        data_files = input_data_filename + "," + output_data_filename
        command = f'python ../src/train_network_and_save_for_iter.py \
                {self._index} \
                --training_interval {training_interval} \
                --num_of_trainings {num_of_trainings}\
                --output_file {autoencoder_filename} \
                --config_file {self._config_file} \
                --fraction_of_data_to_be_saved {config_module.CONFIG_84}\
                --save_to_data_files {data_files} \
                --data_folder {self._dir_path}'
        subprocess.call(command.split())

        return autoencoder.load_from_pkl_file(autoencoder_filename)

    def run_simulation(self,
            commands=None, cuda=None):
        
        print('\n')
        print('----------------------------------------------------------------')
        print(f'running biased simulations \n')

        config_module=importlib.import_module(self._config_file)
        molecule_type=Sutils.create_subclass_instance_using_name(config_module.CONFIG_30)

        
        machine_to_run_simulations=config_module.CONFIG_24
            
        if cuda is None:
            cuda = (config_module.CONFIG_23 == 'CUDA')
        if commands is None:
            commands = self._network.get_commands_for_further_biased_simulations()
        # we do not allow more than config_module.CONFIG_31 simulations failed in each iteration
        machine_independent_run.run_commands(
                machine_to_run_simulations, 
                commands,
                cuda,
                config_module.CONFIG_31,
                ppn=1,
                max_time='01:00:00',
                config_file=self._config_file,
                dir_path=self._dir_path,
                iteration_index=self._index)
        
        directory_with_trajectories = self._dir_path + f'/network_{self._index}'

        # if explicit solvent is used, then remove water from trjaectories
        if config_module.CONFIG_29==True:
            molecule_type.remove_water_mol_and_Cl_from_pdb_file(
                    folder_for_pdb = directory_with_trajectories,
                    preserve_original_file=config_module.CONFIG_50)

            # need to execute the code below only if it is a surface simulation and it has graphene
            # will need to add another function for the other surface types

            if config_module.CONFIG_83 == True:
                molecule_type.remove_graphene_from_pdb_file(
                        folder_for_pdb = directory_with_trajectories,
                        preserve_original_file = config_module.CONFIG_50,
                        filter_expression = lambda x: (not 'aligned' in x and 'rm_tmp' in x ))
        return


class simulation_with_ANN_main(object):
    def __init__(self, num_of_iterations=1,
                 initial_iteration=None,  # this is where we start with
                 training_interval=None,
                 type_of_run="regular",
                 config_file=None,
                 dir_path=None
                 ):
        self._num_of_iterations = num_of_iterations
        self._initial_iteration = initial_iteration
        self._training_interval = training_interval
        self._type_of_run=type_of_run
        self._config_file=config_file
        self._dir_path=dir_path
        return

    def run_one_iteration(self, one_iteration):
        one_iteration.preprocessing(config_file=self._config_file, target_folder=self._dir_path)
        config_module=importlib.import_module(self._config_file)
        assert isinstance(config_module, types.ModuleType), f"The config_module has to be a module type, not {type(config_module)}"

        if one_iteration is None:
            one_iteration = iteration(1, network=None)
        if one_iteration._network is None:
            one_iteration._network = one_iteration.train_network_and_save(
                    training_interval=self._training_interval)   # train it if it is empty
            if one_iteration._network._dir_path is None:
                one_iteration._network._dir_path=self._dir_path
                print("Assigned the path to network") 
        print('writing out trained network parameters')
        one_iteration._network.write_coefficients_of_connections_into_file(
                f"{self._dir_path}/trained_network_{one_iteration._index}.npy")

        # For terminal autoencoder, run 30 biased simulations
        # temp_range = np.arange(-0.9, 1.0, 0.1)
        # pts = np.array([[x, y] for x in temp_range for y in temp_range])

        # following line is used for both regular training and terminal autoencoder: (and should not be commented out)
        model = one_iteration._network
        # if model._dir_path is None:
        #     model._dir_path=self._dir_path
        if self._type_of_run.lower() == "terminal":
            # FOR TRP-CAGE-GRAPHENE IN WATER
            temp_range = np.arange(-1.0, 1.0, 0.1)
            pts = np.array([[x, y] for x in temp_range for y in temp_range])
            #potential_centers = model.get_proper_potential_centers_for_WHAM(
            #        list_of_points=pts,
            #        threshold_radius=0.05*np.sqrt(2),
            #        min_num_of_neighbors=5)
            # temp_range = np.arange(-0.9, 1.0, 0.1)
            # pts = np.array([[x, y] for x in temp_range for y in temp_range])
            potential_centers = model.get_proper_potential_centers_for_WHAM_2(3)
            potential_centers = np.round(potential_centers, 2)
            potential_centers = [list(x) for x in potential_centers]
            cmds = model.get_commands_for_further_biased_simulations(
                    list_of_potential_center=potential_centers,
                    force_constant_for_biased=[3000 for _ in potential_centers],
                    autoencoder_info_file=f"{self._dir_path}/trained_network_{one_iteration._index}.npy")
        else:
            #breakpoint()
            cmds = model.get_commands_for_further_biased_simulations()
            #breakpoint()
            # When NOT running the terminal autoencoder (i.e., normal training of MESA)
        
        print('Obtained the commands for biased simulation')
        #print('The commands for biased simulation are:')
        #print(*cmds, sep = '\n')

        print('running the biased simulation for iteration #%d' % one_iteration._index)
        one_iteration.run_simulation(commands=cmds)
        return

    def run_mult_iterations(self, num=None):
        if num is None:
            num = self._num_of_iterations

        current_iter = self._initial_iteration
        for _ in range(num):
            self.run_one_iteration(current_iter)
            next_index = current_iter._index + 1
            current_iter = iteration(next_index, None,config_file=self._config_file,dir_path=self._dir_path)

        return


class single_biased_simulation_data(object):
    def __init__(
            self, 
            my_network, 
            file_for_single_biased_simulation_coor,
            config_file):
        """my_network is the corresponding network for this biased simulation"""
        self._file_for_single_biased_simulation_coor = file_for_single_biased_simulation_coor
        self._my_network = my_network
        temp_potential_center_string = file_for_single_biased_simulation_coor.split(
            '_pc_[')[1].split(']')[0]
        self._potential_center = [
            float(item) for item in temp_potential_center_string.split(',')]
        self._force_constant = float(
            file_for_single_biased_simulation_coor.split('output_fc_')[1].split('_pc_')[0])
        # self._number_of_data = float(subprocess.check_output(
            # ['wc', '-l', file_for_single_biased_simulation_coor]).decode("utf-8").split()[0])
        self._number_of_data = float(np.load(file_for_single_biased_simulation_coor).shape[0])
        self._config_file = config_file

        if not self._my_network is None:
            if self._my_network._hidden_layers_type[1] == "Circular":
                self._dimension_of_PCs = self._my_network._node_num[2] // 2
            else:
                self._dimension_of_PCs = self._my_network._node_num[2]

        return

    def get_center_of_data_cloud_in_this_biased_simulation(self, input_data_type):
        '''
        Return a (vector) of the center of a set of data in the latent space.
        '''

        config_module=importlib.import_module(self._config_file)
        molecule_type=Sutils.create_subclass_instance_using_name(config_module.CONFIG_30)

        if input_data_type == 'cossin':
            PCs = self._my_network.get_PCs(molecule_type.get_many_cossin_from_coordinates_in_list_of_files(
                [self._file_for_single_biased_simulation_coor]))
        elif input_data_type == 'Cartesian':
            scaling_factor = config_module.CONFIG_49
            temp_data = np.load(
                self._file_for_single_biased_simulation_coor) / scaling_factor
            temp_data = molecule_type.remove_translation(temp_data)
            PCs = self._my_network.get_PCs(temp_data)
        else:
            raise Exception('error input_data_type')

        assert(len(PCs[0]) == self._dimension_of_PCs)

        assert(len(PCs[0]) == self._dimension_of_PCs)
    
        # print()
        assert(len(PCs) == self._number_of_data)
        PCs_transpose = list(zip(*PCs))
        center_of_data_cloud = [sum(x) / len(x) for x in PCs_transpose]
        return center_of_data_cloud

    def get_offset_between_potential_center_and_data_cloud_center(self, input_data_type):
        """see if the push in this biased simulation has an appropriate force constant,
        large offset means that larger force constants are likely needed
        """
        PCs_average = self.get_center_of_data_cloud_in_this_biased_simulation(
            input_data_type)
        offset = [PCs_average[item] - self._potential_center[item]
                  for item in range(self._dimension_of_PCs)]
        return offset
