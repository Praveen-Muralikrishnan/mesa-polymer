"""
Count the number of water molecules in feed and domain
"""

import os
import sys
import numpy as np
import pandas as pd
import re
import math
import statistics
import argparse

class GenITPFiles(object):
    def __init__(self):
        self.parser = argparse.ArgumentParser(prog = 'gen_itp_files', usage = '%(prog)s [-h for help]', \
                                          description = 'Cover a <filename>.top file to <filename>.itp, and make an entry for itp file in topol.top')
        self.parser.add_argument('-o',"--o")
        self.parser.add_argument('-p','--p',
                                 help="Topology file to be modified", 
                                 default="topol.top")
        self.parser.add_argument('-gro',"--gro", 
                                 help='reference gro file')
        self.parser.add_argument('-target_resname','--target_resname',default="SOL",help="residue name of water")
        self.parser.add_argument('-system_name','--system_name',default="Protein on Surface",help="entry for the [system] section in topol.top")
        self.parser.add_argument('-molecule_top_file','--molecule_top_file',required=True,help="name of the molecule top file to be processed")
        self.parser.add_argument('-top_file','--top_file',default="topol.top",help="name of the topology file")
        self.current_path=os.getcwd()
        
        
    def main(self,bash=True,**kwargs):
        if bash==False:
            self.__dict__.update(kwargs)
        else:
            args=self.parser.parse_args()
            param=vars(args)
            for key in param:
                setattr(self,key,param[key])
        print("Running",sys.argv)
        return self.gen_itp_file_from_top_file()
    
    def gen_itp_file_from_top_file(self):

        #Define paths and filenames
        molecule_name = self.molecule_top_file.split('.top',1)[0]
        top_file = self.top_file
        molecule_top_file=self.molecule_top_file
        molecule_itp_file = f"{molecule_name}.itp"

        #Read molecule topology file
        try:
            with open(molecule_top_file, 'r') as f:
                molecule_top_lines = f.readlines()
        except FileNotFoundError:
            print(f"Error: File {molecule_top_file} does not exist")

        #Extract atom, bond, angle, and dihedral sections from molecule topology file
        atom_section = []
        bond_section = []
        pair_section=[]
        angle_section = []
        dihedral_section = []
        other_section = []
        molecule_section=[]
        current_section = None
        molecule_type=''
        for line in molecule_top_lines:
            if line.startswith('[ atoms ]'):
                current_section = atom_section
            elif line.startswith('[ bonds ]'):
                current_section = bond_section
            elif line.startswith('[ pairs ]'):
                current_section = pair_section
            elif line.startswith('[ angles ]'):
                current_section = angle_section
            elif line.startswith('[ dihedrals ]'):
                current_section = dihedral_section
            elif current_section==dihedral_section and line.lower().startswith(';') and 'include' in line.lower():
                current_section=other_section
            elif line.startswith('[ moleculetype ]'):
                current_section= molecule_section
                next_line = molecule_top_lines[molecule_top_lines.index(line)+1]
                while not next_line or next_line.startswith(';'):
                    next_line = molecule_top_lines[molecule_top_lines.index(next_line)+1]
                    molecule_type=next_line.strip().split()[0]
            elif line.startswith('['):
                current_section = other_section
            if current_section is not None:
                current_section.append(line)

        # Write molecule itp file
        with open(molecule_itp_file, 'w') as f:
            # Write force field include statement
            #f.write(f'#include "{forcefield_itp}"\n\n')

            # Write atom, bond, angle, and dihedral sections to molecule itp file
            for section in [molecule_section,atom_section, bond_section, pair_section, angle_section, dihedral_section]:
    
                f.write(f' {section[0].strip()} \n')
                for line in section[1:]:
                    f.write(line)
                f.write('\n')
        f.close()

        if os.path.isfile(top_file):
            #Update top file with include statement for molecule itp file
            with open(top_file, 'r') as f:
                top_lines = f.readlines()
        else:
            top_lines=[f";Began writing topolgy file at molecule {molecule_itp_file}\n"]
        include_lines = []
        ifdef_sections = []
        current_ifdef=[]
        copy_section = False
        for line in molecule_top_lines:
            if line.startswith('#ifdef'):
                current_ifdef.append(line)
                copy_section = True
            if line.startswith('#endif'):
                copy_section = False
                current_ifdef.append(line)
                ifdef_sections.append(current_ifdef)
                current_ifdef = []
            if copy_section and not line.startswith('#ifdef'):
                current_ifdef.append(line)

        for line in top_lines:
            if line.startswith('#ifdef'):
                current_ifdef.append(line)
                copy_section = True
            if line.startswith('#endif'):
                copy_section = False
                current_ifdef.append(line)
                ifdef_sections.append(current_ifdef)
                current_ifdef = []
            if copy_section and not line.startswith('#ifdef'):
                current_ifdef.append(line)
        missing_ifdef_sections = [section for section in ifdef_sections if section[0].strip().split()[1] not in [line.strip().split()[1] for line in top_lines if line.startswith('#ifdef')]]
    
        for line in molecule_top_lines:
            if line.startswith('#include') and not any(line in sublist for sublist in ifdef_sections):
                include_lines.append(line)
        
        include_line_already_present_in_top=[]
        last_include_index=1

        
        for i, line in enumerate(top_lines):
            if line.startswith('#include "') and not any(line in sublist for sublist in ifdef_sections):
                last_include_index = i
                include_line_already_present_in_top.append(''.join(line.strip().split()))
        last_include_index+=1
        for line in include_lines:
            if not ''.join(line.strip().split()) in include_line_already_present_in_top:
                top_lines.insert(last_include_index + 1, line)
                last_include_index+=1
        top_lines.insert(last_include_index+1,f'#include "{molecule_itp_file}"\n')
        
        last_ifdef_index=last_include_index+1
        for i, line in enumerate(top_lines):
            if line.startswith('#endif "'):
                last_ifdef_index = i
        for section in missing_ifdef_sections:
            top_lines.insert(last_ifdef_index+1,'\n')
            last_ifdef_index=last_ifdef_index+1
            for line in section:
                top_lines.insert(last_ifdef_index+1,line)
                last_ifdef_index=last_ifdef_index+1
        # Update molecule section in top file
        molecule_section_start = None
        molecule_section_end = None
        for i, line in enumerate(top_lines):
            if 'molecules' in line:
                molecule_section_start = i + 2
            elif molecule_section_start is not None and line:
                molecule_section_end = i
        if molecule_section_start is None:
            top_lines.append('\n[ system ]\n')
            top_lines.append(';Name\n')
            top_lines.append(f'{self.system_name}\n')
            # Molecule section doesn't exist, so create it
            top_lines.append('\n[ molecules ]\n')
            top_lines.append(f'; Include topology\n')
            top_lines.append(f'{molecule_type}     1\n')
        else:
            # Molecule section exists, so update it
            top_lines.append(f'{molecule_type}     1\n')
        f.close()
        
        # Write updated lines to top file
        with open(top_file, 'w') as f:
            for line in top_lines:
                f.write(line)
        f.close()


    def modify_water_molecules(self):
        try:
            print("Opening gro file...\n ",self.gro)
            gro_file=open(os.path.join(self.current_path,self.gro))

        except IOError as e:
            print("Unable to open" + gro_file +". Please check the file")
    
        #Load atom coordinates in pandas dataframe
        coord=[]
        box=[] 
        n_atoms=0
        for idx,line in enumerate(gro_file):
            if idx==1:
                n_atoms=int(line.split()[0])
            if idx>=2:
                parts=line.split()
                if len(parts)==6:
                    coord.append([parts[0],parts[1],int(parts[2]),float(parts[3]),float(parts[4]), float(parts[5])])
                elif len(parts)==5:
                     coord.append([parts[0],parts[1][0:-5],int(parts[1][-5:]),float(parts[2]),float(parts[3]), float(parts[4])])
                elif len(parts)==3:
                    box.append([parts[0],parts[1], parts[2]])

        box_x=float(box[0][0])
        box_y=float(box[0][1])
        box_z=float(box[0][2])
        labels=["res","atom_type","index","x","y","z"]
        df=pd.DataFrame(coord,columns=labels)
        res_split = df['res'].str.split('(\d+)([A-Za-z]+)',n=1,expand=True)
        res_split.rename(columns={2:'resname_string', 3:'resname_numeric'}, inplace=True)
        res_split['resname']=res_split['resname_string']+res_split['resname_numeric']
        df.insert(loc=1,column='resid',value=res_split[1])
        df['resid']=df['resid'].astype(int)
        df.insert(loc=2,column='resname',value=res_split['resname'])
        df.drop('res',axis=1,inplace=True)
        df=df.reset_index(drop=True)
        gro_file.close()

        #Optional statement to print out complete dataframe
        #pd.set_option('display.max_rows',df.shape[0]+1)

        try:
            print("Opening topology file...\n ",self.top_file)
            top_file=open(os.path.join(self.current_path,self.top_file))
            list_of_lines=top_file.readlines()

        except IOError as e:
            print("Unable to open" + top_file +". Please check the file")

        target_resname_lines=[]
        molecule_line=False
        for idx,line in enumerate(list_of_lines):
            if re.search("molecules",line):
                molecule_line=True
            if re.search(self.target_resname,line) and molecule_line==True:
                target_resname_lines.append(idx)
        if not target_resname_lines:
            target_resname_lines.append(len(list_of_lines))
            list_of_lines.append("")
        line_num=target_resname_lines[0]
        target_resname_lines.pop(0)

        #Finding the number of water molecules in the gro file
        sol_frame=df.loc[df['resname'].str.contains(self.target_resname,case=False)]
        n_target_molecules=len(pd.unique(sol_frame['resid']))
        #n_target_molecules=int(sol_frame.shape[0]/int(self.n_atoms_water))
        print("Number of molecules of the chosen residue:",n_target_molecules)
        
        list_of_lines[line_num]=str(self.target_resname)+"\t\t\t\t"+str(n_target_molecules)+"\n"
        top_file.close()      
        
        print("Writing new topology file:", self.o)
        o=open(os.path.join(self.current_path,self.o),"w+")
        for idx,line in enumerate(list_of_lines):
            if idx not in target_resname_lines:
                o.write(line)

        #o.writelines(list_of_lines)
        
        o.close()
        

        return None

    
if __name__ == "__main__":
    try:
        run=GenITPFiles()
        run.main()
    except (RuntimeError, TypeError, NameError) as e:
       print(e)