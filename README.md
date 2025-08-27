# Predictive design of crystallographic chiral separation

- [Predictive design of crystallographic chiral separation](#predictive-design-of-crystallographic-chiral-separation)
  - [About](#about)
  - [Installation](#installation)
  - [Usage](#usage)
    - [Calculating the representation](#calculating-the-representation)
      - [Creating the database](#creating-the-database)
      - [Running MD trajectories](#running-md-trajectories)
      - [Calculating the representations](#calculating-the-representations)
    - [Reproducing the results](#reproducing-the-results)

## About

Repository for training the models described in the paper [Predictive design of crystallographic chiral separation](https://www.nature.com/articles/s41467-025-62825-4).

## Installation

1. Clone the repository
2. Install the requiremetns
3. Intall the package using pip

```bash
git clone https://github.com/RokasEl/DiastereomericResolutions
cd DiastereomericResolutions
pip install -r requirements.txt
pip install .
```
You might wish to create a separate environment for this.

## Usage

### Calculating the representation

We represent racemate-separating agent pairs as sets of atom-densities centered on each atom in the pair. 
These representations are too expensive to calculate during runtime, so, we precompute them and store them in .npz files. 

To help organize the representations, we use a central database of unique molecules (see `molecules.db` and [this](DiastereomericResolutions/main/molecule_db.py) file).
This database assigns a unique ID to each molecule AND its enantiomers. That is, two enantiomers have the same ID. The architecture of the model makes it agnostic to the order of the molecules, so we can use the same ID for both enantiomers.

The overall workflow then looks like this:
1. Create a database of unique molecules.
2. Run MD trajectories of racemate-separating agent pairs. This is done using the `run_md.py` script. See [below](#running-md-trajectories) for more details.
3. Calculate the representations using the `run_reps.py` script. See [below](#calculating-the-representations) for more details.

#### Creating the database

Compounds can be added to the database by using `DiastereomericResolutions/cli.py` script, which takes in a path to a CSV file that contains `reactant` and `separator` columns.

Alternatively, the `run_md.py` script will automatically add new molecules to the database.

#### Running MD trajectories

Running thousands of MD trajectories can be computationally expensive, and prone to errors in handling completed/uncompleted jobs. To help with this, we use the `run_md.py` script, which takes in file(s) with the diastereomeric resolutions data and creates a database of which MD trajectories have been completed and which still need to be run.

After the database has been created, the jobs can be run using:

```bash
python run_md.py run-needed-md --jobs $num_workers
```

#### Calculating the representations

Similar to the MD jobs, the `run_reps.py` script takes in files with the diastereomeric resolutions data and creates a database of which representations have been calculated and which still need to be calculated. Once the database has been created, the representations can be calculated using:

```bash
python run_reps.py run-needed-reps --jobs $num_workers
```

### Reproducing the results

To train the same ensemble models as in the paper, you need to use `train_model.py` script two times. First, we pretrain the regression models. Then, we train the classification models on the pre-trained regression models. To prepare the exact splits used in the paper, see `JupyterNotebooks/01_RetrospectiveValidationDataSplitting.ipynb`.

```bash
python -m DiastereomericResolutions.train_model \
  PATH_TO_TRAIN_FILE \
  SAVE_PATH \
  --job-name SOME_NAME \
  --pretrained-compressor-path ./TrainedModelsNew/trained_ae.torch \
  --model-task regression \
  --num-epochs 100 \
  --use-best-weights \
  --random-seed 42
```
For each train file, we used seeds ranging from 42 to 47. The `--use-best-weights` flag is used to save the best weights based on the validation loss.

Then, we train the classification models using the pre-trained regression models.

```bash
python -m DiastereomericResolutions.train_model \
  PATH_TO_TRAIN_FILE \
  SAVE_PATH \
  --job-name SOME_NAME \
  --pretrained-compressor-path ./TrainedModelsNew/trained_ae.torch \
  --model-task classification \
  --num-epochs 100 \
  --use-best-weights \
  --random-seed 42 \
  --finetune-path PATH_TO_PRETRAINED_REGRESSOR
```

See the `./slurm_submission_scripts` folder for the scripts used to train the models on a cluster.

Once the models, have been trained, you can use the ```JupyterNotebooks/02_RunningPredictionsRetrospectiveExperiment.ipynb``` notebook to reproduce the retrospective results. You can also download the pre-trained model weights from [here](https://datadryad.org/dataset/doi:10.5061/dryad.d2547d89c).

## Cite
If you found this code useful, please cite the associated article:

```
@article{elijosius_predictive_2025,
	title = {Predictive design of crystallographic chiral separation},
	volume = {16},
	issn = {2041-1723},
	url = {https://www.nature.com/articles/s41467-025-62825-4},
	doi = {10.1038/s41467-025-62825-4},
	language = {en},
	number = {1},
	urldate = {2025-08-27},
	journal = {Nature Communications},
	author = {Elijošius, Rokas and King-Smith, Emma and Faber, Felix A. and Bernier, Louise and Berritt, Simon and Farrell, William P. and Hou, Xinjun and Klug-McLeod, Jacquelyn L. and Mustakis, Jason and Sach, Neal W. and Yang, Qingyi and Howard, Roger M. and Lee, Alpha A.},
	month = aug,
	year = {2025},
	note = {Publisher: Nature Publishing Group},
	keywords = {Chemical engineering, Cheminformatics, Process chemistry},
	pages = {7977},
}
```
