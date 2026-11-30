# Environments

Use separate environments for action inference (Python 3.10) and VideoJev (Python 3.11).

```bash
conda create -n latch-action python=3.10 pip -y
conda run -n latch-action python -m pip install -r environments/action.txt
conda create -n latch-reader python=3.11 pip -y
conda run -n latch-reader python -m pip install -r environments/reader.txt
```

Simulator assets, datasets, and CUDA toolchains are external.
