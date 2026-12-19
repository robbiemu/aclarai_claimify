# aclarai-claimify changelog

## 0.2.0 · Coordinated beta

- Unified the three-stage pipeline, configuration, output and prompt handling. Preserved the standalone API and the original service behavior.
- Base installs support injected completion. The contracts adapter targets Python 3.11+. DSPy and optimization are separate optional extras.
- Contract extraction checks source spans and stage inputs. Standalone graph inputs expose the legacy ID properties.
- The project license follows the checked-in GNU LGPL version 3. The previous README referred to MIT in error.
- Earlier 0.1.0 was a source version. Move existing environments with an explicit extras selection.

The package version is independent of the shared interface level, which remains at 1. Use the matching [coordinated release](https://github.com/robbiemu/aclarai/releases) and its exact dependency set in a fresh environment.
