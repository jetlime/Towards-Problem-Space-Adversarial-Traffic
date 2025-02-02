Adversarial Traffic Generator
=============================

![](../figures/attack_structure.png)

# Installing

We assume you are located in the root folder of this project, in bash run,

```bash
python -m venv ./adversarial-traffic-generator/venv
source ./adversarial-traffic-generator/venv/bin/activate
pip install -e ./adversarial-traffic-generator/
```

# Running

- Download UNSW_NB15 training dataset `https://staff.itee.uq.edu.au/marius/NIDS_datasets/#RA1`, and move to `./UNSW-NB15/UNSW-NB15.csv`
- Build and save training and testing sets using `./UNSW-NB15/build_datasets.ipynb`.
- Build and save a dummy model using `./UNSW-NB15/build_model.ipynb`.
 

```bash
$ ronids --help
usage: ronids [-h] [-c file] [-v]

Adversarial machine learning robustness evaluations for ML based N-IDS.

options:
  -h, --help            show this help message and exit
  -c file, --configs file
                        relative path to the yaml configuration file. Defaults to ./config.yml.
  -v, --verbose         Set logging level to INFO to obtain information about the internal program execution. Without the verbose flag, only Errors
                        are displayed in stdout.
```
