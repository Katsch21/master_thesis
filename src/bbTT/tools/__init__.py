# Command line tools. Every module exposes ``build_parser() -> ArgumentParser`` and ``main(argv) -> int``;
# the thin wrapper ``bin/bbtt-<name>`` calls main (module ``sum_sizes`` -> ``bbtt-sum-sizes``), so the logic
# lives (and is updated) here. The arguments themselves are defined in ``bbTT.cli`` (flags and groups), a
# tool only names the groups it takes; ``ParserBuilder.parse`` shows the help on a bare call.
# ``bbtt-help`` imports the modules and lists them from their parsers, so keep torch out of module imports.
