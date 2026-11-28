# Experiment Data and Analysis

Create a `<date>_<feature>_<configuration>` subdirectory for each actual run.
Include the experiment record, configuration, lightweight raw samples, and
analysis tables. Use the [experiment template](../templates/experiment-record.md)
and link the run from its implementation report.

Available records:

- `baseline-validation/`: environment and baseline tooling checks.
- `component-replay/`: initial 19-test implementation run, retained as historical evidence.
- `component-replay-final/`: expanded 21-test run including real FA2 and empty ranks.
- `joint-placement-checks/`: final static-cover integration validation and component measurements.

See each run's source hashes; an intermediate successful run may precede later
source changes. These runs contain no full-checkpoint output videos or multi-GPU
performance measurements. The [baseline report](../reports/baseline-instrumentation.md)
records historical environment checks.

Store large artifacts in run directories or external storage and record their
locations and checksums. Do not commit weights, videos, or large traces here.
