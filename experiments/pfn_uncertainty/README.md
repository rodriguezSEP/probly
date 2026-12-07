# How to use tabpfn in probly

## Installation

```sh
    uv sync --group tabpfn
```

Test if tabpfn is installed

```sh
    uv run python -c "import tabpfn; from importlib.metadata import version; print(version('tabpfn'))"
```

Should show >=10.0.0

## Licence

To use TabPFN-Models a licence ist required.

1. Getting licence and API-Key
    - Login/Registration on https://ux.priorlabs.ai
    - Accept licence for TabPFN-3
    - Copy the API-Key given in the browser

2. Setting key as enviroment variable

```sh
    $env:TABPFN_TOKEN = "<api-key>"
    $env:TABPFN_NO_BROWSER = "1"
```

3. Run programm

```sh
    uv run --no-sync python "<path/filename>"
```
