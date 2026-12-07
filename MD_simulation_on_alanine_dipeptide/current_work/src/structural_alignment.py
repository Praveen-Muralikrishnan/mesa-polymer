"""
modified from the code: https://gist.github.com/andersx/6354971
"""

import Bio.PDB, argparse, subprocess, os
from MDAnalysis import *
from MDAnalysis.analysis.align import *
from MDAnalysis.analysis.rms import rmsd
import types
import importlib
import pdb

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sample_path",
            type=str,
            help="path (file or folder) of pdb file(s) to be aligned")
    parser.add_argument("--ignore_aligned_file",
            type=int,
            default=1)
    parser.add_argument("--ref",
            type=str,
            help="reference pdb file")
    parser.add_argument("--name",
            type=str,
            default=None,
            help='name of the aligned pdb file')
    parser.add_argument('--remove_original',
            help='remove original pdb file after doing structural alignment',
            action="store_true")
    parser.add_argument('--suffix',
            type=str, 
            default="",
            help="string that appends at the end of filename")
    parser.add_argument('--atom_selection',
            type=str,
            default='backbone',
            help='atom_selection_statement for alignment')
    parser.add_argument('--config_file',
                      type=str,
                      help='')
    args = parser.parse_args()
    
    ref_pdb = args.ref

    config_module=importlib.import_module(args.config_file)


    traj_files = subprocess.check_output([
        'find', args.sample_path, '-name', "*.pdb", '-o', '-name', '*.dcd']
        ).decode("utf-8").strip().split('\n')
    if args.ignore_aligned_file:
        traj_files = [x for x in traj_files if not '_aligned' in x]
    if config_module.CONFIG_40 == "explicit":
        # use files w/o solvent for alignment 
        traj_files = [x for x in traj_files if '_rm_tmp' in x]

        if config_module.CONFIG_83 == True:
            # use files w/ graphene for alignment
            traj_files = [x for x in traj_files if not '_rm_gra' in x]

    for sample_traj in traj_files:
        print("starting structural alignment for: \n %s" % sample_traj)
    
        if args.name is None:
            output_pdb_file = sample_traj[:-4] + '_aligned%s.pdb' % (args.suffix)
        else:
            output_pdb_file = parser.name
    
        if os.path.exists(output_pdb_file) and os.path.getmtime(sample_traj) < os.path.getmtime(output_pdb_file):
            print("aligned file already exists: \n %s (remove previous one if needed) \n" % output_pdb_file)
        else:
            ref = Universe(ref_pdb)
            m_traj = Universe(ref_pdb, sample_traj)
            if config_module.CONFIG_83 == True:
                # only structurally align using the x and y coordinates of trajectory
                # and reference configuration. This preserves the z-coordinate of atoms
                # from the original trajectory.
                # In other words, the structural alignment is conducted only by rotating
                # the structure about the z axis -- the rotational alignment is done 
                # using the x-y projections of the two structures.
                with Writer(output_pdb_file, ref.atoms.n_atoms) as w:
                    for ts in m_traj.trajectory:
                        #breakpoint()
                        #atom_selection = args.atom_selection
                        protein_atom_selection = 'protein'
                        # save z-coord from trajectory
                        z_coordinates = m_traj.select_atoms(protein_atom_selection).positions[:, 2] 
                        
                        # make z-coord of trajectory = 0 
                        m_traj_temp = m_traj.select_atoms(protein_atom_selection).positions
                        m_traj_temp[:, 2] = 0
                        m_traj.select_atoms(protein_atom_selection).positions = m_traj_temp 
                       
                        # make z-coord of ref structure = 0
                        ref_temp = ref.select_atoms(protein_atom_selection).positions
                        ref_temp[:, 2]  = 0 
                        ref.select_atoms(protein_atom_selection).positions = ref_temp  # make z-coord = 0
                       
                        # check if rotation matrix does not change z coordinate
                        m_traj_main_atoms = m_traj.select_atoms(args.atom_selection).positions
                        ref_main_atoms = ref.select_atoms(args.atom_selection).positions
                        rot_matrix, rmsd = rotation_matrix(
                                m_traj_main_atoms - m_traj.select_atoms(protein_atom_selection).center_of_mass(),
                                ref_main_atoms - ref.select_atoms(protein_atom_selection).center_of_mass())

                        # it is possible that the rotation matrix can contain a value of -1 for the third 
                        # value of the third column vector - this value is a 'free' variable, in that
                        # it has no contribution to the RMSD (since all points have a z-coordinate of 0).
                        # 
                        # But, this column vector is still a unit vector and since the x and y coordinates
                        # are 0, this z coordinate can only be 1 or -1. 
                        # From empirical observation, it is possible that a value of -1 is in the matrix.
                        # This value is not desired because the tranformation creates a mirror image of the original
                        # structure reflected about the x-y plane.

                        # Change the z-coord of third column vector to +1, if it is -1. 
                        if round(rot_matrix[2][2]) == -1:
                            rot_matrix[2][2] = 1

                        # create an assert statement to ensure that rotation matrix
                        # does not change z coord
                        try:
                            assert (round(rot_matrix[0][2]) == 0 and
                                    round(rot_matrix[1][2]) == 0 and
                                    round(rot_matrix[2][0]) == 0 and
                                    round(rot_matrix[2][1]) == 0 and
                                    (round(rot_matrix[2][2]) == 1))
                        except:
                            print(f'timestep {ts} failed the assert test above')
                            print('Rotation matrix: ')
                            print(rot_matrix)
                            print('exiting MESA')
                            exit()

                        # align frame to ref where z-coord = 0
                        # i.e., rotational alignment of x-y projections
                      
                        protein_center_of_mass = m_traj.select_atoms('protein').atoms.center_of_mass()
                        ref_center_of_mass = ref.select_atoms('protein').atoms.center_of_mass()
                        # applying the rotation
                        rotated_coordinates = np.transpose(
                                np.dot(
                                    rot_matrix, 
                                    np.transpose(
                                        m_traj.select_atoms('all').positions - protein_center_of_mass)))
                                        #m_traj.select_atoms('protein').positions - protein_center_of_mass)))
                       
                        # align the protein to reference protein COM
                        m_traj.select_atoms('all').positions = rotated_coordinates
                        m_traj.select_atoms('all').positions += ref_center_of_mass

                        # Previous method of using alignto from MDAnalysis
                        # alignto(m_traj, reference = ref, select = args.atom_selection)  
                        
                        # replace aligned z-coordinates (which are 0) with prev coord
                        m_traj_temp = m_traj.select_atoms(protein_atom_selection).positions
                        m_traj_temp[:,2] += z_coordinates
                        m_traj.select_atoms(protein_atom_selection).positions = m_traj_temp 
                        w.write(m_traj)
            else:
               AlignTraj(
                       m_traj,
                       reference=ref,
                       filename=output_pdb_file,
                       select=args.atom_selection).run()
            
            print("finished structural alignment and created file: \n %s \n" 
                    % output_pdb_file)
    
            if args.remove_original:
                subprocess.check_output(['rm', sample_traj])
                print("%s removed!" % sample_traj)
       
if __name__ == '__main__':
    main()
"""
modified from the code: https://gist.github.com/andersx/6354971
"""

