# Installation

You must use conda environment : <https://docs.conda.io/en/latest/index.html>

## Users

### Create a new environment with surrogate installed in there

```bash

mamba create -n surrogate -c openalea3 -c conda-forge  openalea.surrogate
mamba activate surrogate
```

Install surrogate in a existing environment

```bash
mamba install -c openalea3 -c conda-forge openalea.surrogate
```

### (Optional) Test your installation

```bash
mamba install -c conda-forge pytest
git clone https://github.com/openalea/surrogate.git
cd surrogate/test; pytest
```

## Developers

### Install From source

```bash
# Install dependency with conda
mamba env create -n phm -f conda/environment.yml
mamba activate surrogate

# Clone surrogate and install
git clone https://github.com/openalea/surrogate.git
cd surrogate
pip install .

# (Optional) Test your installation
cd test; pytest
```
