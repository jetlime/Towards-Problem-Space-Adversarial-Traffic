Towards problem-space adversarial traffic
=========================================

## Requirements

1. Datasets

The reproduction of our experiments requires to download the two NF-v2 NetFlow datasets provided by the University of Queensland: 

- [NF-UNSW-NB15-v2](https://espace.library.uq.edu.au/view/UQ:ffbb0c1)
- [NF-CSE-CIC-IDS2018-v2](https://espace.library.uq.edu.au/view/UQ:e9636b7)

Place the two dataset `.csv` files in the ``./data`` subfolder.

2. Installation

> Note: Our experimental scrips have only been tested with Python 3.9, any other version of python are not compatible with our scripts.

```bash
python -m venv ./venv
source ./venv/bin/activate
pip install -r ./requirements.txt
```

## Repository Structure

- ``./autoencoder.ipynb``, ``./deep-neural-network.ipynb`` and ``./random-forest-classifier.ipynb``: Traning of the three target evaluation models. 
- ``./evaluation-feature-space.ipynb``: Benchmarking the robustness of the three target models against a set of feature space attacks. 
- ``./evaluation-problem-space.ipynb``: Benchmarking the robustness of the three target models against our proposed problem-space attacks.
- ``./utils.py``: contains shared utility functions as well as the tweakable exploration parameters.
