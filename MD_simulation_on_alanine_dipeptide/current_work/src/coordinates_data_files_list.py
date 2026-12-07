from src.helper_func import *
import importlib
import types

class coordinates_data_files_list(object):
    def __init__(self,list_of_dir_of_coor_data_files=None,config_file=None):

        self._config_file=config_file
        config_module=importlib.import_module(self._config_file)
        assert isinstance(config_module,types.ModuleType), f"The config_module has to be a module type, not {type(config_module)}"

        if list_of_dir_of_coor_data_files==None:
            list_of_dir_of_coor_data_files=config_module.CONFIG_1
        # to avoid passing the string in the constructor
        assert (isinstance(list_of_dir_of_coor_data_files, list))  
        
        self._list_of_dir_of_coor_data_files = list_of_dir_of_coor_data_files
        self._list_of_coor_data_files = []

        for item in self._list_of_dir_of_coor_data_files:
            self._list_of_coor_data_files += subprocess.check_output(
                    '''find %s -name "*coordinates.npy"''' % item, shell=True).decode(
                            "utf-8").strip().split('\n')

        # remove duplicates
        self._list_of_coor_data_files = list(set(self._list_of_coor_data_files)) 
        self._list_of_coor_data_files = [file for file in self._list_of_coor_data_files
                if 'npy' in file]  # remove empty strings
        self._list_of_coor_data_files = [x for x in self._list_of_coor_data_files
                if os.stat(x).st_size > 0]   # remove empty files
        self._list_of_coor_data_files.sort()                # to be consistent
        self._list_num_frames = [np.load(_1).shape[0] for _1
                in self._list_of_coor_data_files]  

        return

    def create_sub_coor_data_files_list_using_filter_conditional(self, filter_conditional):
        """
        :param filter_conditional: a lambda conditional expression on file names
        :return: a coordinates_data_files_list object
        """
        temp_coor_files = list(filter(filter_conditional, self._list_of_coor_data_files))
        return coordinates_data_files_list(list_of_dir_of_coor_data_files=temp_coor_files,config_file=self._config_file)

    def get_list_of_coor_data_files(self):
        '''
        Return a list of the 'npy' files stored in the object
        '''

        return self._list_of_coor_data_files

    def get_coor_data(self, scaling_factor, format='npy'):
        ''' 
        Return data from list of coor data files (*npy or *txt).
        Divide values by scaling factor before returning.
        '''

        result = np.concatenate([Helper_func.load_npy(item, format=format) for item in
            self._list_of_coor_data_files], axis=0)
        result /= scaling_factor
        assert (sum(self._list_num_frames) == result.shape[0])
        return result

    def get_list_of_corresponding_pdb_dcd(self):
        '''
        Return the pdb/dcd file(s) corresponding to the npy/txt file(s) in object.
        '''

        list_of_corresponding_pdb_files = [x.strip().replace('_coordinates.npy', '.pdb')
                for x in self.get_list_of_coor_data_files()]
        for item in range(len(list_of_corresponding_pdb_files)):
            if not os.path.exists(list_of_corresponding_pdb_files[item]):
                list_of_corresponding_pdb_files[item] = list_of_corresponding_pdb_files[item].replace('.pdb', '.dcd')
                try:
                    assert os.path.exists(list_of_corresponding_pdb_files[item])
                except:
                    raise Exception('%s does not exist!' % list_of_corresponding_pdb_files[item])

        return list_of_corresponding_pdb_files

    def write_pdb_frames_into_file_with_list_of_coor_index(self, list_of_coor_index, out_file_name, verbose=True):
        """
        This function picks several frames from pdb files, and write a new pdb file as
        output.
        We could use this together with the mouse-clicking callback implemented in the
        scatter plot: first we select a few points interactively in the scatter plot,
        and get corresponding index in the data point list, the we find the corresponding
        pdb frames with the index
        """
        Helper_func.backup_rename_file_if_exists(out_file_name)
        list_of_coor_index.sort()
        pdb_files = self.get_list_of_corresponding_pdb_dcd()
        accum_sum = np.cumsum(np.array(self._list_num_frames))  # use accumulative sum to find corresponding pdb files
        for item in range(len(accum_sum)):
            if item == 0:
                temp_index_related_to_this_pdb_file = [x for x in list_of_coor_index if x < accum_sum[item]]
            else:
                temp_index_related_to_this_pdb_file = [x for x in list_of_coor_index
                        if accum_sum[item - 1] <= x < accum_sum[item]]
                temp_index_related_to_this_pdb_file = [x - accum_sum[item - 1] for x in
                        temp_index_related_to_this_pdb_file]
            temp_index_related_to_this_pdb_file.sort()

            if len(temp_index_related_to_this_pdb_file) != 0:
                if verbose: print(pdb_files[item])
                with open(pdb_files[item], 'r') as in_file:
                    content = in_file.read().split('MODEL')[1:]  # remove header
                    frames_to_use = [content[ii] for ii in
                            temp_index_related_to_this_pdb_file]
                    with open(out_file_name, 'a') as out_file:
                        for frame in frames_to_use:
                            out_file.write("MODEL" + frame)

        return

    def get_pdb_name_and_corresponding_frame_index_with_global_coor_index(self, coor_index):
        '''
        Return the pdb/dcd file and frame number which corresponds to
        the specified index.
        
        The index runs over all npy/txt files used in the input of
        training the autoencoder (i.e., not 'aligned' npy/txt file(s))
        '''
        # identify which of the training data files 
        # corresponds to the 'coor_index' where 
        # indices are running counter over all files
        # in the training data
        for item, temp_pdb in zip(self._list_num_frames,
                self.get_list_of_corresponding_pdb_dcd()):
            if coor_index < item: break 
            else: coor_index -= item
        return temp_pdb, coor_index

    def concat_all_pdb_files(self, out_pdb_file):
        """
        Why don't I use 'cat' in terminal? since I want to make order consistent
        with Python sort() function 
        """
        with open(out_pdb_file, 'w') as outfile:
            for fname in self.get_list_of_corresponding_pdb_dcd():
                with open(fname) as infile:
                    outfile.write(infile.read())
        return

    def get_list_of_line_num_of_coor_data_file():
        '''
        Return a list with the number of configurations in the pdb files
        '''
