# MESA applications: alanine dipeptide and hydrophobic polymers

Selected application workflows for alanine dipeptide in vacuum and water, and hydrophobic polymers in vacuum and water, assembled by Praveen Muralikrishnan from work using the Ferguson group's molecular enhanced sampling with autoencoders (MESA) framework.

MESA learns collective variables using autoencoders and uses them to guide enhanced sampling. The underlying framework is credited to its original authors. This repository focuses on the selected molecular systems; shared framework modules retain their original multi-system classes and interfaces.

## Organization

The source layout follows the research code:

```text
MD_simulation_on_alanine_dipeptide/current_work/
  setup.py
  src/                         MESA modules and system configurations
  resources/                   alanine and polymer alignment references
  target/system_setup/
    Alanine_dipeptide/          alanine preparation scripts
    Alanine_dipeptide_water/    aqueous alanine preparation and simulation scripts
    hydrophobic_polymer/       vacuum polymer simulation and input files
    hydrophobic_polymer_water/  aqueous polymer simulation and input files
```

## Environment

Use a Linux scientific-computing environment with OpenMM/CUDA, MDAnalysis, NumPy, SciPy, scikit-learn, Biopython, MDTraj and the neural-network backend used by the configuration. The framework also uses ANN_Force, PLUMED with ANN support, OpenMM-PLUMED, plumed_helper and cluster-management utilities. GROMACS is used by system-preparation scripts. The source uses both legacy `simtk` and `openmm` imports and legacy neural-network APIs; choose mutually compatible dependency versions.

Install the source package from `MD_simulation_on_alanine_dipeptide/current_work`:

```sh
python -m pip install -e .
```

Activate your scientific environment before running. External Python helpers must be installed or available on `PYTHONPATH`. Configure the runtime with environment variables:

```sh
export MESA_EXECUTION_MODE=local
export OPENMM_PLUGIN_DIR=/absolute/path/to/openmm/plugins
# Optional, if OpenMM does not discover the PLUMED plugin automatically:
# export MESA_OPENMM_PLUMED_LIBRARY=/absolute/path/to/libOpenMMPlumedCUDA.so
```

For Slurm, set `MESA_EXECUTION_MODE=cluster` and `MESA_SLURM_PARTITION` to your partition. `MESA_SLURM_GRES` defaults to `gpu:1` for GPU jobs. Jobs inherit the submitting environment; optionally set `MESA_JOB_ENV_SCRIPT` to an absolute path to a shell script that loads your site's modules and activates the environment. No personal account, email or cluster installation path is built into these settings.

The preparation scripts expect `gmx` on `PATH`. Coordinate, topology and force-field paths remain relative to the existing system directories.

## Alanine vacuum simulation

The standalone OpenMM example uses the included alanine reference and OpenMM's `amber99sb.xml`. Run from `current_work/target/Alanine_dipeptide`:

```sh
python alanine_dipeptide_simulation.py
```

It minimizes the structure and runs 400,000 steps at 2 fs with CUDA, writing `output_trial.pdb`, `output_trial.dcd` and `output_trial.out`. This standalone XML-based example is separate from the GROMACS-topology-based MESA runner.

For MESA, supply prepared coordinate/topology pairs under `target/system_setup/Alanine_dipeptide` or `Alanine_dipeptide_water`, matching the configuration. The vacuum runner expects `ala_dip_neutral.gro` and `topol.top`; the aqueous runner expects `solv_ala_dip_neutral.gro`, `topol.top` and `charmm36-jul2017.ff`. The setup scripts also require `ions.mdp`. Supply these inputs from your preparation protocol before launching MESA.

An Amber99SB directory from the group repository is included under `Alanine_dipeptide/amber99sb.ff`; retain its force-field notices and verify it against the topology used for your run.

## Polymer simulations

Run from the appropriate `target/system_setup/hydrophobic_polymer*` directory so relative topology includes resolve:

```sh
python run_simulation.py runs/run_1
```

Both scripts minimize energy, equilibrate and run production with CUDA. The vacuum script uses the vacuum GRO/TOP pair. The aqueous script selects the TIP3P GRO/TOP pair; alternative TIP4P/2005 and TIP4P-Ew inputs are retained alongside it. Switching models requires a matching coordinate/topology pair and appropriate simulation settings.

Production output is written as `output_nomass.pdb` and `output_nomass.txt` in the requested directory. Inspect the force field, atom selections, thermostat and ensemble settings for the intended scientific protocol before running.

## Autoencoder workflow

The retained configurations are:

- `config_ala_dip_2d.py`: alanine, two-dimensional latent representation.
- `config_ala_dip_3d.py`: alanine, three-dimensional latent representation.
- `config_ala_dip_water_2d.py`: aqueous alanine.
- `config_hydrophobic_polymer.py`: aqueous TIP3P polymer, NPT and training settings.
- `config_hydrophobic_polymer_vacuum.py`: vacuum polymer, NVT and the same training settings.

MESA runs require system-specific simulation inputs, compatible biasing plugins and an initial ensemble for training. A configuration alone does not define the complete simulation protocol. Run the driver from `current_work/src`, passing the configuration and the path to your prepared initial ensemble:

```sh
python main_work.py --config_file config_ala_dip_2d.py --type_of_run regular --num_of_iterations 1 --basin_run_path /path/to/initial/ensemble
```

The driver creates a run directory under `target/` and orchestrates training and simulation jobs. Configure and verify the selected system's simulation inputs before using this command.

For polymer MESA, select the corresponding configuration and supply your initial ensemble. The runner uses matching vacuum or TIP3P GRO/TOP inputs. The vacuum thermostat includes all 26 polymer atoms; the aqueous biased runner uses Langevin dynamics. The configurations use a fixed starting structure (`CONFIG_74 = False`).

The vacuum model retains the periodic box and PME settings of the supplied protocol. The biased polymer runner disables CHARMM dispersion correction. Review these settings when comparing biased and unbiased simulations.

Polymer analysis includes radius of gyration and end-to-end distance methods for solvent-stripped trajectories. The free-energy projection uses radius of gyration; end-to-end distance is available separately.

## Attribution

Please cite the framework publications:

- Chen, Wei, and Andrew L. Ferguson. “Molecular enhanced sampling with autoencoders: On-the-fly collective variable discovery and accelerated free energy landscape exploration.” *Journal of Computational Chemistry* 39.25 (2018): 2079–2102.
- Chen, Wei, Aik Rui Tan, and Andrew L. Ferguson. “Collective variable discovery and enhanced sampling using autoencoders: Innovations in network architecture and error function design.” *The Journal of Chemical Physics* 149.7 (2018): 072312.

The source builds on the [SAMPEL group MESA repository](https://github.com/SAMPEL-Group/mesa_on_surfaces), including polymer functionality from its `hydrophobic_polymer_cg_bulk` branch.

The upstream MIT notice is preserved in [Licence.md](Licence.md). Original source authorship and force-field notices are retained. The software license does not replace the terms or citation requirements of third-party force fields, simulation engines or external plugins.
