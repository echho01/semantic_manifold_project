The local server uses the existing t241 PyTorch environment and a project-local
dependency directory. Run the following from the repository root.
```bash
export PYTHONPATH="$PWD/.cache/pydeps"
~/miniforge3/envs/t241/bin/python -m pip install --no-deps --target "$PYTHONPATH" gudhi==3.11.0
~/miniforge3/envs/t241/bin/python -c 'import gudhi,torch; torch.manual_seed(1115); print(gudhi.__version__, [(x,(torch.eye(3,device=x)@torch.ones(3,device=x)).sum().item()) for x in ("cuda:0","cuda:1")])'
```
