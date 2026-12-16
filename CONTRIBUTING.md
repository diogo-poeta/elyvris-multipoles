# Contributing

Help is welcome. Replies can take a few days.

## Ways to help

- **Feedback:** tried the package, even only the first example? Tell us what worked and what didn't with the [Feedback form](https://github.com/diogo-poeta/elyvris-multipoles/issues/new?template=feedback.yml). This is the most useful help right now.
- **Problem:** an install error, a crash or a number you do not trust: [open an issue](https://github.com/diogo-poeta/elyvris-multipoles/issues/new/choose) with the "Problem" form.
- **Idea:** a solver, file format or example you would use: the "Idea" form.
- **Small task:** pick a [`good first issue`](https://github.com/diogo-poeta/elyvris-multipoles/labels/good%20first%20issue) and comment before you start.

## Run it

```bash
git clone https://github.com/diogo-poeta/elyvris-multipoles.git
cd elyvris-multipoles
pip install -e . matplotlib
python examples/first_anapole.py
```

## Check it

```bash
python -m unittest discover -s tests -t . -v
```

Tests that need MENP's demo data, CuPy or h5py are skipped with a message when those are missing. [`tests/README.md`](tests/README.md) explains how to get the data and what each test measures.

## Pull requests

- One small change per pull request, against `main`.
- Say what changed and which tests you ran.
- Physics needs a source: the paper a formula or a reference result comes from.
- A change to a number the package reports needs a test that compares it with an answer obtained another way (Mie theory, a published result, or a solver's own flux).
- Code translated from MENP keeps MENP's MIT notice (`third_party/MENP_LICENSE.txt`).
- Never commit passwords, keys or credentials.

Follow the [code of conduct](CODE_OF_CONDUCT.md). Contributions are released under the MIT licence ([`LICENSE`](LICENSE)).
