#!/bin/bash
# Activate your GROMACS environment before running this script.
command -v gmx >/dev/null || { echo "gmx is not on PATH" >&2; exit 1; }

#Exit the script if there is an error
#set -e

#Load the required packages

#gromacs

#openbabel

##Add the hydrogen atoms to the protein structure
#obabel \
#   -ipdb alanine_dipeptide.pdb \
#   -O alanine_dipeptide_protonated.pdb \
#   -h

#Convert pdb file to gro and top files for protein
gmx pdb2gmx \
    -f alanine_dipeptide.pdb \
    -o alanine_dipeptide.gro \
    -p topol.top \
    -water tip3p \
    -ignh \
    -ff amber99sb 

#Modify the box dimensions 
gmx editconf \
    -f alanine_dipeptide.gro \
    -o alanine_dipeptide_resize.gro\
    -c \
    -box 2.5 2.5 2.5

#Add ions to the system, if needed
gmx grompp \
    -f ions.mdp \
    -c alanine_dipeptide_resize.gro \
    -p topol.top \
    -o ions.tpr

gmx genion \
    -s ions.tpr \
    -p topol.top \
    -o ala_dip_neutral.gro \
    -neutral <<EOF
15
EOF
