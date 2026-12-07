#!/bin/bash
# Activate your GROMACS environment before running this script.
command -v gmx >/dev/null || { echo "gmx is not on PATH" >&2; exit 1; }

#Exit the script if there is an error
#set -e

#Load the required packages

#gromacs

#openbabel

#Add the hydrogen atoms to the protein structure
#obabel \
#   -ipdb alanine_dipeptide.pdb \
#   -O alanine_dipeptide_protonated.pdb \
#   -h

#Convert pdb file to gro and top files for protein
gmx pdb2gmx \
    -f alanine_dipeptide.pdb \
    -o alanine_dipeptide.gro \
    -p topol.top \
    -ignh \
    -ff charmm36-jul2017  \
    -water tip3p \
    -ter <<EOF
3
4
EOF
#Put this option back in gmx pdb2gmx when needed
#    -ignh\

#python gen_itp_files.py -molecule_top_file alanine_dipeptide.top

gmx editconf \
    -f alanine_dipeptide.gro \
    -o alanine_dipeptide_expanded.gro\
    -c \
    -box 2.5 2.5 2.5

#Solvate the system
gmx solvate \
    -cp alanine_dipeptide_expanded.gro \
    -o solv_ala_dip.gro \
    -p topol.top

#Add ions to the system, if needed
gmx grompp \
    -f ions.mdp \
    -c solv_ala_dip.gro \
    -p topol.top \
    -o ions.tpr

gmx genion \
    -s ions.tpr \
    -p topol.top \
    -o solv_ala_dip_neutral.pdb \
    -neutral <<EOF
15
EOF
