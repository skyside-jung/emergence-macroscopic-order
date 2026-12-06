# Reproduction

The derived tables and executed scripts are provided. The original input archives are not duplicated here due to size. The following identities refer to the archived files used in the retrospective analyses, not to individual source files from the GitHub repository:

- `V2.zip` (also supplied as V2(1).zip), SHA-256: `f3b5cbeedd5d6e69fdc5af828cca397cd5a37b1697294d511e1f6d6c66e1f3f1`.
- `full_summary(1).zip`, SHA-256: `d5cdaf55aebd53974df510365ae62b64ad3f4ec11c91990ce1a6023d650dfb48`.

Check whether these exact inputs are available from the original data archive; if not, obtain them from the author. Full raw-input reproduction requires both inputs. Figure 9 can be reproduced with the included derived tables alone.

## Figure-only reproduction

From this directory:

```bash
python -m pip install -r requirements.txt
python plot_physical_reference.py p4_analysis figures/physical_reference.pdf
```

Use a separate working copy of this directory to retain the original archived results. The script checks the 844-record denominator and the three reported recognition fractions.

## Retrospective analysis

Run in a separate working copy of this directory with the two input archives placed here. The commands assume Linux/bash (e.g., WSL) and a C++17 compiler. The original scripts were executed under the software versions in requirements.txt; numerical results can vary across environments.

```bash
python p123/analyze_v2.py V2.zip p123
python p123/scaling.py p123
g++ -O3 -shared -fPIC -std=c++17 p123/wrapping.cpp -o p123/libwrapping.so
python p123/wrapping.py V2.zip p123
python p123/geometry_checks.py p123
python p123/plot_results.py p123
python p4_analysis/spectrum.py V2.zip p4_analysis/spectrum.csv
python p4_analysis/compare.py 'full_summary(1).zip' p123/p1_cell_time.csv p123/p3_wrap_summary.csv p4_analysis/spectrum.csv p4_analysis
python p4_analysis/persistence.py p123/p3_wrap_replicas.csv.gz p4_analysis/wrap_persistence.csv
(cd p4_analysis && python transition_checks.py)
python plot_physical_reference.py p4_analysis figures/physical_reference.pdf
```

These commands document the executed analysis sequence; the complete sequence was not independently rerun after packaging. No new Monte Carlo trajectory generation is needed.
